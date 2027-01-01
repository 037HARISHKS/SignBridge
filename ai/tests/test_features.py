"""Feature extraction, resampling and fixture-drift tests."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from ai.training import features as F

ROOT = Path(__file__).resolve().parents[2]


def hand(rng: random.Random, cx: float, cy: float) -> list[list[float]]:
    return [[cx + rng.uniform(-0.06, 0.06), cy + rng.uniform(-0.08, 0.08), rng.uniform(-0.03, 0.03)] for _ in range(21)]


def pose(dx: float = 0.0, dy: float = 0.0, s: float = 1.0) -> list[list[float]]:
    base = [(0.5, 0.3), (0.62, 0.5), (0.38, 0.5), (0.66, 0.68), (0.34, 0.68), (0.6, 0.8), (0.4, 0.8)]
    return [[0.5 + (x - 0.5) * s + dx, 0.5 + (y - 0.5) * s + dy, 0.0, 0.99] for x, y in base]


def transform(points, dx, dy, s, cx=0.5, cy=0.5):
    if points is None:
        return None
    return [[cx + (p[0] - cx) * s + dx, cy + (p[1] - cy) * s + dy, p[2] * s, *p[3:]] for p in points]


def test_layout_matches_spec():
    assert F.FEATURE_DIM == 147
    assert F.HAND_BLOCK == 66 and F.POSE_BLOCK == 15
    assert F.BLOCKS == [(0, 66), (66, 66), (132, 15)]


def test_missing_parts_give_zero_blocks_and_flags():
    v = F.frame_features({"t": 0, "lh": None, "rh": None, "pose": None}, 4 / 3)
    assert v.shape == (147,) and not v.any()


def test_translation_and_scale_invariance():
    """Moving / scaling the whole person (camera distance, position) must not change features."""
    rng = random.Random(1)
    frame = {"t": 0, "lh": hand(rng, 0.62, 0.55), "rh": hand(rng, 0.38, 0.6), "pose": pose()}
    moved = {"t": 0, "lh": transform(frame["lh"], 0.05, -0.03, 0.8), "rh": transform(frame["rh"], 0.05, -0.03, 0.8),
             "pose": transform(frame["pose"], 0.05, -0.03, 0.8)}
    a, b = F.frame_features(frame, 4 / 3), F.frame_features(moved, 4 / 3)
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_hand_shape_is_wrist_relative_and_scale_normalised():
    rng = random.Random(2)
    h = hand(rng, 0.5, 0.5)
    v = F.frame_features({"t": 0, "lh": h, "rh": None, "pose": pose()}, 1.0)
    assert v[0] == 1.0
    assert v[1:4].tolist() == [0.0, 0.0, 0.0]  # wrist itself
    # distance wrist -> middle MCP (landmark 9) is 1 after normalisation
    assert math.isclose(math.hypot(v[1 + 9 * 3], v[2 + 9 * 3]), 1.0, rel_tol=1e-9)


def test_fallback_body_frame_without_reliable_pose():
    rng = random.Random(3)
    h = hand(rng, 0.5, 0.5)
    low_vis = [[*p[:3], 0.1] for p in pose()]
    a = F.frame_features({"t": 0, "lh": h, "rh": None, "pose": low_vis}, 4 / 3)
    b = F.frame_features({"t": 0, "lh": h, "rh": None, "pose": None}, 4 / 3)
    np.testing.assert_allclose(a, b)
    assert a[132] == 0.0  # pose block flagged absent


def test_degenerate_hand_is_treated_as_missing():
    v = F.frame_features({"t": 0, "lh": [[0.3, 0.3, 0.0]] * 21, "rh": None, "pose": pose()}, 4 / 3)
    assert not v[:66].any()


def test_resample_interpolates_short_gaps_only():
    d = F.FEATURE_DIM
    feats = np.zeros((3, d))
    feats[0, 66], feats[0, 67] = 1.0, 0.0     # right hand present, value 0
    feats[1, 66] = 0.0                         # right hand missing
    feats[2, 66], feats[2, 67] = 1.0, 1.0     # right hand present, value 1
    # gap of 200 ms between present frames 0 and 2 -> interpolated
    out = F.resample([0.0, 100.0, 200.0], feats, 0.0, 200.0, n=3)
    assert out[1, 66] == 1.0 and math.isclose(out[1, 67], 0.5)
    # gap of 1000 ms -> nearest within 150 ms or absent
    out = F.resample([0.0, 500.0, 1000.0], feats, 0.0, 1000.0, n=3)
    assert out[1, 66] == 0.0


def test_resample_empty_input():
    assert not F.resample([], np.zeros((0, F.FEATURE_DIM)), 0, 2000).any()


def test_sequence_shape_and_dtype():
    rng = random.Random(4)
    frames = [{"t": i * 70.0, "lh": None, "rh": hand(rng, 0.4, 0.5), "pose": pose()} for i in range(28)]
    x = F.sequence_features(frames, 4 / 3, 0.0, 2000.0)
    assert x.shape == (30, 147) and x.dtype == np.float32


def test_shared_fixture_is_up_to_date():
    """If this fails, features.py changed: regenerate fixtures (python -m ai.scripts.generate_fixtures)
    and bump feature_spec.json 'version' -- the browser and existing models depend on these numbers."""
    fx = json.loads((ROOT / "shared" / "fixtures" / "feature_fixture.json").read_text(encoding="utf-8"))
    assert fx["feature_spec"] == F.FEATURE_SPEC_VERSION
    for case in fx["frames"]:
        np.testing.assert_allclose(F.frame_features(case["frame"], case["aspect"]), case["expected"], atol=1e-9,
                                   err_msg=case["name"])
    for case in fx["sequences"]:
        got = F.sequence_features(case["frames"], case["aspect"], case["t_start"], case["t_end"])
        np.testing.assert_allclose(got, case["expected"], atol=1e-6, err_msg=case["name"])


@pytest.mark.parametrize("n", [1, 2, 30])
def test_target_times(n):
    ts = F.target_times(100.0, 2100.0, n)
    assert len(ts) == n and ts[-1] == 2100.0
