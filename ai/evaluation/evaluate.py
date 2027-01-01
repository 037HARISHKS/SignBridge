"""Re-evaluate an exported model (the ONNX file the browser uses) on its test split.

    .venv/bin/python -m ai.evaluation.evaluate ai/models/<version> [--raw-dir DIR] [--split test]

This runs ONNX Runtime -- not PyTorch -- so the reported numbers describe the
deployed artifact. Writes confusion_matrix_<split>.csv and per_class_<split>.csv
into the model folder and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ai.training.dataset import DEFAULT_RAW_DIR, load_dataset
from ai.training.export import onnx_session
from ai.training.features import sample_features

from .metrics import classification_report, selective_metrics


def evaluate(model_dir: Path, raw_dir: Path, split_name: str = "test") -> dict:
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    split = json.loads((model_dir / "splits.json").read_text(encoding="utf-8"))
    labels: list[str] = meta["labels"]
    ids = set(split[split_name])
    report = load_dataset(raw_dir, None)
    samples = [s for s in report.valid if s["id"] in ids and s["label"] in labels]
    missing = len(ids) - len(samples)
    if not samples:
        raise SystemExit(f"none of the {len(ids)} {split_name} samples were found in {raw_dir}")
    x = np.stack([sample_features(s) for s in samples]).astype(np.float32)
    y = np.asarray([labels.index(s["label"]) for s in samples])
    sess = onnx_session(model_dir / "model.onnx")
    probs = sess.run([meta["output_name"]], {meta["input_name"]: x})[0]
    rep = classification_report(y, probs.argmax(1), labels)
    bg = labels.index(meta["background_label"]) if meta.get("background_label") else None
    rep["selective"] = selective_metrics(probs, y, [0.5, 0.6, 0.7, 0.8, 0.9], bg)
    rep["missing_samples"] = missing
    pd.DataFrame(rep["confusion_matrix"], index=labels, columns=labels).to_csv(
        model_dir / f"confusion_matrix_{split_name}.csv")
    pd.DataFrame(rep["per_class"]).to_csv(model_dir / f"per_class_{split_name}.csv", index=False)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    a = ap.parse_args()
    rep = evaluate(a.model_dir, a.raw_dir, a.split)
    print(json.dumps({k: rep[k] for k in ("num_samples", "accuracy", "macro_precision", "macro_recall", "macro_f1",
                                          "classes_evaluated", "missing_samples")}, indent=2))
    print(pd.DataFrame(rep["per_class"]).to_string(index=False))


if __name__ == "__main__":
    main()
