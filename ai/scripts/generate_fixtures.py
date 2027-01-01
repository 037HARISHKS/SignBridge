"""Generate cross-language test fixtures.

    .venv/bin/python -m ai.scripts.generate_fixtures

* shared/fixtures/feature_fixture.json -- raw frames + the features this Python
  reference produces. The TypeScript tests (frontend/src/ai/features.test.ts)
  must reproduce them, which guarantees browser and training features match.
* shared/fixtures/model_fixture/ -- a tiny randomly initialised SignGRU exported
  with the same exporter as real models, plus PyTorch outputs for a fixed input.
  The frontend test runs it with onnxruntime-web to prove the browser runtime
  executes our exported graph correctly. (Random weights: it is a runtime test,
  not a sign model.)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from ai.training.export import export_onnx
from ai.training.features import FEATURE_SPEC_VERSION, SEQ_LEN, frame_features, sequence_features
from ai.training.model import ModelConfig, SignGRU

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "shared" / "fixtures"


def rand_hand(rng: random.Random, cx: float, cy: float) -> list[list[float]]:
    return [[round(cx + rng.uniform(-0.08, 0.08), 5), round(cy + rng.uniform(-0.1, 0.1), 5),
             round(rng.uniform(-0.05, 0.05), 5)] for _ in range(21)]


def rand_pose(rng: random.Random, vis: float = 0.95) -> list[list[float]]:
    base = [(0.5, 0.3), (0.62, 0.5), (0.38, 0.5), (0.66, 0.68), (0.34, 0.68), (0.6, 0.8), (0.4, 0.8)]
    return [[round(x + rng.uniform(-0.01, 0.01), 5), round(y + rng.uniform(-0.01, 0.01), 5),
             round(rng.uniform(-0.2, 0.2), 5), vis] for x, y in base]


def feature_fixture() -> dict:
    rng = random.Random(123)
    degenerate = [[0.4, 0.4, 0.0]] * 21
    frames = [
        {"name": "both_hands_full_pose", "aspect": 640 / 480,
         "frame": {"t": 0, "lh": rand_hand(rng, 0.65, 0.55), "rh": rand_hand(rng, 0.35, 0.55), "pose": rand_pose(rng)}},
        {"name": "right_hand_low_visibility_shoulders", "aspect": 640 / 480,
         "frame": {"t": 0, "lh": None, "rh": rand_hand(rng, 0.4, 0.6), "pose": rand_pose(rng, vis=0.2)}},
        {"name": "left_hand_no_pose_720p", "aspect": 1280 / 720,
         "frame": {"t": 0, "lh": rand_hand(rng, 0.6, 0.5), "rh": None, "pose": None}},
        {"name": "empty_frame", "aspect": 640 / 480, "frame": {"t": 0, "lh": None, "rh": None, "pose": None}},
        {"name": "degenerate_hand", "aspect": 640 / 480,
         "frame": {"t": 0, "lh": degenerate, "rh": None, "pose": rand_pose(rng)}},
    ]
    for case in frames:
        case["expected"] = frame_features(case["frame"], case["aspect"]).tolist()

    # Irregular timestamps, a short right-hand dropout (interpolated) and a long
    # left-hand gap (not interpolated), pose missing for a while.
    seq = []
    t = 0.0
    for i in range(24):
        f = {"t": round(t, 1), "lh": None, "rh": None, "pose": rand_pose(rng)}
        if i not in (7, 8):
            f["rh"] = rand_hand(rng, 0.35 + i * 0.005, 0.55)
        if i < 5 or i > 15:
            f["lh"] = rand_hand(rng, 0.65, 0.55)
        if 10 <= i <= 13:
            f["pose"] = None
        seq.append(f)
        t += rng.uniform(55, 120)
    sequences = [
        {"name": "irregular_with_gaps", "aspect": 640 / 480, "t_start": 0.0, "t_end": 2000.0, "frames": seq},
        {"name": "sliding_window_tail", "aspect": 640 / 480, "t_start": seq[-1]["t"] - 2000.0, "t_end": seq[-1]["t"],
         "frames": seq},
    ]
    for case in sequences:
        case["expected"] = sequence_features(case["frames"], case["aspect"], case["t_start"], case["t_end"]).tolist()
    return {"feature_spec": FEATURE_SPEC_VERSION, "sequence_length": SEQ_LEN, "tolerance": 1e-5,
            "frames": frames, "sequences": sequences}


def model_fixture(out_dir: Path) -> None:
    torch.manual_seed(0)
    model = SignGRU(ModelConfig(input_dim=147, num_classes=5, hidden=32))
    model.set_normalization(torch.zeros(147), torch.ones(147))
    model.eval()
    export_onnx(model, out_dir / "model.onnx")
    x = np.random.default_rng(5).normal(size=(2, SEQ_LEN, 147)).astype(np.float32)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(x)), dim=-1).numpy()
    (out_dir / "io.json").write_text(json.dumps({"input_shape": list(x.shape), "input": x.reshape(-1).tolist(),
                                                 "expected_probs": probs.tolist(), "tolerance": 1e-4}), encoding="utf-8")


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "feature_fixture.json").write_text(json.dumps(feature_fixture()), encoding="utf-8")
    md = FIXTURES / "model_fixture"
    md.mkdir(exist_ok=True)
    model_fixture(md)
    print(f"fixtures written to {FIXTURES}")


if __name__ == "__main__":
    main()
