"""Train the SignGRU isolated-sign classifier on CPU, evaluate it and export ONNX.

Usage (from the repository root)::

    .venv/bin/python -m ai.training.train                 # real data in ai/dataset/raw
    .venv/bin/python -m ai.training.train --epochs 40 --hidden 128

Every number written to the output folder is computed from the data; nothing is
estimated or filled in. If the dataset is too small the script says so and stops.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch
    from torch import nn
except (ImportError, OSError) as exc:  # pragma: no cover - environment problem, not a code path
    raise SystemExit(
        f"Could not load NumPy/PyTorch: {exc}\n"
        "- Run training with the project's Python: scripts\\train.cmd on Windows, scripts/train.sh on macOS/Linux\n"
        "  (plain `python` is usually a different Python without the packages).\n"
        "- On Windows, an error about a missing DLL (c10.dll, fbgemm.dll, WinError 126) means the Microsoft Visual C++\n"
        "  Redistributable is missing: install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and try again."
    ) from exc

from ai.evaluation.metrics import classification_report, recommend_threshold, selective_metrics

from .augment import augment_sample
from .dataset import (BACKGROUND_LABEL, DEFAULT_EXTERNAL_DIR, DEFAULT_RAW_DIR, DEFAULT_SPLITS, DEFAULT_VOCAB, load_dataset,
                      load_vocabulary, make_split, save_split, summarize, vocabulary_labels)
from .export import INPUT_NAME, OUTPUT_NAME, OPSET, benchmark_cpu, export_onnx, verify_parity
from .features import FEATURE_DIM, FEATURE_SPEC_VERSION, SEQ_LEN, SPEC, sample_features
from .model import ModelConfig, SignGRU, count_parameters

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = ROOT / "ai" / "models"
PRETRAINED_DIR = ROOT / "ai" / "pretrained"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def total_ram_gb() -> float | None:
    try:
        if platform.system() == "Darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 1024**3
        if platform.system() == "Linux":
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal"):
                        return int(line.split()[1]) / 1024**2
    except Exception:  # noqa: BLE001 - informational only
        return None
    return None


def hardware_profile() -> dict[str, Any]:
    """Pick conservative CPU settings for the machine we are running on."""
    cores = os.cpu_count() or 2
    ram = total_ram_gb()
    low = cores <= 2 or (ram is not None and ram < 6)
    return {
        "cpu": platform.processor() or platform.machine(),
        "cores": cores,
        "ram_gb": round(ram, 1) if ram else None,
        "profile": "low" if low else "standard",
        "threads": 1 if cores <= 2 else min(4, max(1, cores // 2)),
        "batch_size": 16 if low else 32,
    }


def build_arrays(samples: list[dict], label_index: dict[str, int], rng: random.Random | None = None,
                 aug_copies: int = 0, mirror: bool = False) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for s in samples:
        xs.append(sample_features(s))
        ys.append(label_index[s["label"]])
        for _ in range(aug_copies):
            xs.append(sample_features(augment_sample(s, rng, use_mirror=mirror)))
            ys.append(label_index[s["label"]])
    if not xs:
        return np.zeros((0, SEQ_LEN, FEATURE_DIM), np.float32), np.zeros((0,), np.int64)
    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.int64)


def predict_probs(model: SignGRU, x: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.softmax(model(torch.from_numpy(x[i:i + batch])), dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.cfg.num_classes), np.float32)


def external_datasets(root: Path = DEFAULT_EXTERNAL_DIR) -> list[Path]:
    """Public datasets already converted to landmarks (ai/dataset/external/<name>/)."""
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []


def data_folders(args: argparse.Namespace) -> list[Path]:
    if args.pretrained:  # built-in starter model: public data only, never anyone's own recordings
        return external_datasets()
    dirs = list(args.raw_dir or [DEFAULT_RAW_DIR])
    if not args.no_external and not args.synthetic:
        dirs += external_datasets()
    return dirs


def train(args: argparse.Namespace) -> Path:
    t_start = time.time()
    hw = hardware_profile()
    threads = args.threads or hw["threads"]
    batch_size = args.batch_size or hw["batch_size"]
    torch.set_num_threads(threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    print(f"[hardware] {hw}  -> threads={threads} batch_size={batch_size}")

    data_dirs = data_folders(args)
    if not data_dirs:
        raise SystemExit("no public datasets in ai/dataset/external yet: import one first, e.g. "
                         "python -m ai.scripts.import_isl_emergency --zips <folder with the downloaded zips>")
    print(f"[dataset] reading {', '.join(str(d) for d in data_dirs)}")
    report = load_dataset(data_dirs, None if args.no_vocab else args.vocab, include_bad=False)
    for e in report.errors:
        print(f"[dataset:error] {e}")
    for w in report.warnings[:20]:
        print(f"[dataset:warn] {w}")
    if report.errors and args.strict:
        raise SystemExit("dataset has errors (run `python -m ai.scripts.validate_dataset`); aborting because --strict")
    samples = report.valid
    if args.labels:
        wanted = set(args.labels.split(","))
        samples = [s for s in samples if s["label"] in wanted]

    counts: dict[str, int] = {}
    for s in samples:
        counts[s["label"]] = counts.get(s["label"], 0) + 1
    if args.no_vocab:
        ordered = sorted(counts)
    else:
        ordered = [g for g in vocabulary_labels(load_vocabulary(args.vocab)) if g in counts]
    labels = [g for g in ordered if counts[g] >= args.min_samples]
    dropped = sorted(set(counts) - set(labels))
    if dropped:
        print(f"[dataset] ignoring labels with < {args.min_samples} samples: {dropped}")
    samples = [s for s in samples if s["label"] in set(labels)]
    sign_labels = [g for g in labels if g != BACKGROUND_LABEL]
    if len(sign_labels) < 2:
        raise SystemExit(f"need at least 2 sign labels with >= {args.min_samples} samples each; "
                         f"found {len(sign_labels)}. Record more data in the Recognition Studio.")
    label_index = {g: i for i, g in enumerate(labels)}
    summary = summarize(samples)
    print(f"[dataset] {summary['num_samples']} samples, {len(labels)} labels, "
          f"{summary['num_participants']} participants")

    split = make_split(samples, seed=args.seed)
    for w in split.warnings:
        print(f"[split:warn] {w}")
    by_id = {s["id"]: s for s in samples}
    train_s = [by_id[i] for i in split.train]
    val_s = [by_id[i] for i in split.val]
    test_s = [by_id[i] for i in split.test]
    assert not (set(split.train) & set(split.val)) and not (set(split.train) & set(split.test)), "split leakage"
    print(f"[split] {split.strategy}: train={len(train_s)} val={len(val_s)} test={len(test_s)} "
          f"participants={split.participants}")

    x_train, y_train = build_arrays(train_s, label_index, rng, args.aug_copies, args.mirror)
    x_val, y_val = build_arrays(val_s, label_index)
    x_test, y_test = build_arrays(test_s, label_index)
    print(f"[features] train={x_train.shape} (incl. {args.aug_copies} augmented copies/sample) "
          f"val={x_val.shape} test={x_test.shape}")

    cfg = ModelConfig(input_dim=FEATURE_DIM, num_classes=len(labels), hidden=args.hidden, layers=args.layers,
                      dropout=args.dropout, bidirectional=args.bidirectional)
    model = SignGRU(cfg)
    flat = torch.from_numpy(x_train.reshape(-1, FEATURE_DIM))
    model.set_normalization(flat.mean(0), flat.std(0))
    print(f"[model] {cfg.to_dict()} params={count_parameters(model)}")

    class_counts = np.bincount(y_train, minlength=len(labels)).astype(np.float64)
    weights = None
    if args.class_weights:
        weights = torch.tensor(class_counts.sum() / np.maximum(class_counts, 1) / len(labels), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)

    history: list[dict[str, float]] = []
    best_state, best_score, best_epoch, bad_epochs = None, (-1.0, -1e9), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xt))
        total_loss, correct = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            logits = model(xt[idx])
            loss = loss_fn(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * len(idx)
            correct += int((logits.argmax(1) == yt[idx]).sum())
        row = {"epoch": epoch, "train_loss": total_loss / len(xt), "train_accuracy": correct / len(xt)}
        if len(x_val):
            pv = predict_probs(model, x_val)
            rep = classification_report(y_val, pv.argmax(1), labels)
            row.update(val_loss=float(nn.functional.nll_loss(torch.log(torch.from_numpy(pv) + 1e-9),
                                                              torch.from_numpy(y_val))),
                       val_accuracy=rep["accuracy"], val_macro_f1=rep["macro_f1"])
            # macro-F1 first; validation loss breaks ties (F1 saturates on easy data)
            score = (round(rep["macro_f1"], 6), -row["val_loss"])
        else:
            score = (0.0, -row["train_loss"])
        history.append(row)
        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 5 == 0:
            print("[train] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if bad_epochs >= args.patience:
            print(f"[train] early stop at epoch {epoch} (best epoch {best_epoch})")
            break
    model.load_state_dict(best_state)
    train_seconds = time.time() - t_start

    # ---------------- evaluation (best checkpoint) ----------------
    bg_index = label_index.get(BACKGROUND_LABEL)
    evaluation: dict[str, Any] = {"labels": labels, "best_epoch": best_epoch}
    recommended = 0.7
    if len(x_val):
        pv = predict_probs(model, x_val)
        evaluation["val"] = classification_report(y_val, pv.argmax(1), labels)
        evaluation["val"]["selective"] = selective_metrics(pv, y_val, THRESHOLDS, bg_index)
        # never recommend accepting very low-confidence predictions (unknown-sign safety)
        recommended = min(0.95, max(0.5, recommend_threshold(evaluation["val"]["selective"])))
    if len(x_test):
        pt = predict_probs(model, x_test)
        evaluation["test"] = classification_report(y_test, pt.argmax(1), labels)
        evaluation["test"]["selective"] = selective_metrics(pt, y_test, THRESHOLDS, bg_index)
    else:
        print("[eval:warn] empty test split -- no test metrics will be reported")

    # ---------------- export ----------------
    version = args.version or ("isl-gru-" + datetime.now().strftime("%Y%m%d-%H%M%S")
                               + ("-synthetic" if args.synthetic else ""))
    if args.pretrained:
        version = args.version or ("isl-starter-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir = Path(PRETRAINED_DIR if args.pretrained else args.out_dir) / version
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "labels": labels, "seq_len": SEQ_LEN,
                "feature_spec": FEATURE_SPEC_VERSION}, out_dir / "model.pt")
    onnx_path = out_dir / "model.onnx"
    export_onnx(model, onnx_path)
    probe = x_test[:8] if len(x_test) else x_train[:8]
    parity = verify_parity(model, onnx_path, probe)
    latency = benchmark_cpu(onnx_path)
    print(f"[export] {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KiB), parity max|diff|={parity:.2e}, "
          f"ORT CPU 1-thread latency p50={latency['p50_ms']:.3f} ms")

    created = datetime.now(timezone.utc).isoformat()
    metrics_summary = {}
    for name in ("val", "test"):
        if name in evaluation:
            metrics_summary[f"{name}_accuracy"] = evaluation[name]["accuracy"]
            metrics_summary[f"{name}_macro_f1"] = evaluation[name]["macro_f1"]
            metrics_summary[f"{name}_samples"] = evaluation[name]["num_samples"]
    metadata = {
        "version": version,
        "created_at": created,
        "synthetic": bool(args.synthetic),
        "pretrained": bool(args.pretrained),
        "datasets": [d.name for d in data_dirs if d.parent == DEFAULT_EXTERNAL_DIR]
                    + (["own recordings"] if any(d == DEFAULT_RAW_DIR for d in data_dirs) else []),
        "framework": "pytorch-gru",
        "feature_spec": FEATURE_SPEC_VERSION,
        "sequence_length": SEQ_LEN,
        "feature_dim": FEATURE_DIM,
        "window_seconds": SPEC["window_seconds"],
        "labels": labels,
        "background_label": BACKGROUND_LABEL if BACKGROUND_LABEL in labels else None,
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
        "output_is_probability": True,
        "opset": OPSET,
        "architecture": cfg.to_dict(),
        "parameters": count_parameters(model),
        "onnx_bytes": onnx_path.stat().st_size,
        "recommended_threshold": recommended,
        "recommended_margin": 0.15,
        "split_strategy": split.strategy,
        "split_warnings": split.warnings,
        "metrics_summary": metrics_summary,
        "onnx_parity_max_abs_diff": parity,
        "python_ort_cpu_latency_ms": latency,
        "training": {"epochs_run": len(history), "best_epoch": best_epoch, "seconds": round(train_seconds, 1),
                     "batch_size": batch_size, "threads": threads, "lr": args.lr, "aug_copies": args.aug_copies,
                     "mirror_augmentation": args.mirror, "class_weights": args.class_weights, "seed": args.seed,
                     "hardware": hw, "torch": torch.__version__},
    }
    evaluation["dataset"] = {**summary, "split": split.to_json()["participants"],
                             "split_sizes": {"train": len(train_s), "val": len(val_s), "test": len(test_s)}}
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "splits.json").write_text(json.dumps(split.to_json(), indent=2), encoding="utf-8")
    if not args.synthetic and not args.pretrained and args.raw_dir is None:
        save_split(split, DEFAULT_SPLITS)
    print(json.dumps({"version": version, "out_dir": str(out_dir), **metrics_summary,
                      "recommended_threshold": recommended}, indent=2))
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, action="append", default=None,
                    help="sample folder (repeatable); default ai/dataset/raw")
    ap.add_argument("--no-external", action="store_true",
                    help="do not add the public datasets in ai/dataset/external (added by default)")
    ap.add_argument("--pretrained", action="store_true",
                    help="build the built-in starter model from ai/dataset/external only, into ai/pretrained")
    ap.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    ap.add_argument("--no-vocab", action="store_true", help="use whatever labels the data contains")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--version", default=None)
    ap.add_argument("--labels", default=None, help="comma-separated subset of labels to train on")
    ap.add_argument("--min-samples", type=int, default=5, help="ignore labels with fewer samples")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=None, help="default: chosen from hardware")
    ap.add_argument("--threads", type=int, default=None, help="default: chosen from hardware")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--aug-copies", type=int, default=4, help="augmented copies per training sample")
    ap.add_argument("--mirror", action="store_true", help="also use left/right mirror augmentation")
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strict", action="store_true", help="abort if any sample fails validation")
    ap.add_argument("--synthetic", action="store_true", help="mark the model as trained on SYNTHETIC data")
    return ap


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
