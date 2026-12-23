"""Export a trained SignGRU to ONNX and verify it against PyTorch."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from .features import FEATURE_DIM, SEQ_LEN
from .model import ModelConfig, ProbabilityWrapper, SignGRU

INPUT_NAME = "landmarks"
OUTPUT_NAME = "probs"
OPSET = 17


def export_onnx(model: SignGRU, path: Path, seq_len: int = SEQ_LEN) -> None:
    model.eval()
    wrapper = ProbabilityWrapper(model).eval()
    dummy = torch.zeros(1, seq_len, model.cfg.input_dim, dtype=torch.float32)
    kwargs = dict(input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                  dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
                  opset_version=OPSET, do_constant_folding=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # TorchScript-based exporter: handles nn.GRU without extra dependencies.
            torch.onnx.export(wrapper, (dummy,), str(path), dynamo=False, **kwargs)
        except TypeError:  # older torch without the `dynamo` argument
            torch.onnx.export(wrapper, (dummy,), str(path), **kwargs)


def onnx_session(path: Path, threads: int = 1):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def verify_parity(model: SignGRU, path: Path, inputs: np.ndarray, atol: float = 1e-4) -> float:
    """Max absolute difference between PyTorch and ONNX Runtime probabilities."""
    model.eval()
    with torch.no_grad():
        ref = torch.softmax(model(torch.from_numpy(inputs.astype(np.float32))), dim=-1).numpy()
    sess = onnx_session(path)
    out = sess.run([OUTPUT_NAME], {INPUT_NAME: inputs.astype(np.float32)})[0]
    diff = float(np.abs(ref - out).max())
    if diff > atol:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff:.2e} (> {atol})")
    return diff


def benchmark_cpu(path: Path, runs: int = 200, seq_len: int = SEQ_LEN, dim: int = FEATURE_DIM) -> dict[str, float]:
    """Single-thread ONNX Runtime CPU latency for one window (batch 1)."""
    sess = onnx_session(path, threads=1)
    x = np.random.default_rng(0).normal(size=(1, seq_len, dim)).astype(np.float32)
    for _ in range(10):
        sess.run([OUTPUT_NAME], {INPUT_NAME: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run([OUTPUT_NAME], {INPUT_NAME: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {"runs": runs, "mean_ms": float(arr.mean()), "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95))}


def load_checkpoint(path: Path) -> tuple[SignGRU, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SignGRU(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-export a checkpoint (model.pt) to ONNX")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: model.onnx next to the checkpoint")
    args = ap.parse_args()
    model, ckpt = load_checkpoint(args.checkpoint)
    out = args.out or args.checkpoint.with_name("model.onnx")
    export_onnx(model, out, ckpt.get("seq_len", SEQ_LEN))
    x = np.random.default_rng(1).normal(size=(4, ckpt.get("seq_len", SEQ_LEN), model.cfg.input_dim)).astype(np.float32)
    diff = verify_parity(model, out, x)
    print(json.dumps({"onnx": str(out), "max_abs_diff": diff, "bytes": out.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
