"""Dataset validation, splitting, metrics, and an end-to-end train -> ONNX run on SYNTHETIC data."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from ai.evaluation.metrics import classification_report, recommend_threshold, selective_metrics
from ai.scripts.make_synthetic_dataset import generate, make_sample
from ai.training.dataset import load_dataset, make_split, validate_sample


@pytest.fixture(scope="module")
def synthetic_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("syn")
    generate(d, classes=4, participants=4, reps=5, seed=3)
    return d


def _sample(**over):
    import random
    s = make_sample(0, "P01", {"scale": 1, "dx": 0, "dy": 0, "speed": 1, "noise": 0.002}, random.Random(0))
    s.update(over)
    return s


def test_valid_sample_passes():
    assert validate_sample(_sample()) == []


@pytest.mark.parametrize("change,needle", [
    ({"consent": False}, "consent"),
    ({"schema": "other"}, "schema"),
    ({"frames": []}, "fewer than 5"),
    ({"metadata": {}}, "width/height"),
])
def test_invalid_samples_are_reported(change, needle):
    assert any(needle in p for p in validate_sample(_sample(**change)))


def test_bad_landmark_shape_is_rejected():
    s = _sample()
    s["frames"][3]["rh"] = [[0.1, 0.2, 0.0]] * 20
    assert any("21" in p for p in validate_sample(s))


def test_load_dataset_flags_duplicates_and_bad_quality(tmp_path):
    a = _sample()
    (tmp_path / "a.json").write_text(json.dumps(a), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps(a), encoding="utf-8")  # duplicate id
    c = _sample(id="c", annotation={"quality": "bad"})
    (tmp_path / "c.json").write_text(json.dumps(c), encoding="utf-8")
    rep = load_dataset(tmp_path, None)
    assert len(rep.valid) == 1 and rep.excluded_bad_quality == 1
    assert any("duplicate" in e for e in rep.errors)


def test_split_is_participant_independent(synthetic_dir):
    samples = load_dataset(synthetic_dir, None).valid
    split = make_split(samples, seed=1)
    part = {s["id"]: s["participant_id"] for s in samples}
    groups = [{part[i] for i in ids} for ids in (split.train, split.val, split.test)]
    assert split.strategy == "participant-independent"
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
    assert len(split.train) + len(split.val) + len(split.test) == len(samples)


def test_split_with_two_and_one_participants_warns(synthetic_dir):
    samples = load_dataset(synthetic_dir, None).valid
    two = [s for s in samples if s["participant_id"] in ("SYN-P01", "SYN-P02")]
    split = make_split(two)
    test_parts = {s["participant_id"] for s in two if s["id"] in set(split.test)}
    train_parts = {s["participant_id"] for s in two if s["id"] in set(split.train)}
    assert not (test_parts & train_parts) and split.warnings
    one = [s for s in samples if s["participant_id"] == "SYN-P01"]
    split1 = make_split(one)
    assert split1.strategy == "participant-dependent"
    assert any("DEPENDENT" in w for w in split1.warnings)
    assert not (set(split1.train) & set(split1.test))


def test_metrics_on_known_confusion_matrix():
    y_true = np.array([0, 0, 0, 1, 1, 2])
    y_pred = np.array([0, 0, 1, 1, 1, 0])
    rep = classification_report(y_true, y_pred, ["a", "b", "c"])
    assert rep["accuracy"] == pytest.approx(4 / 6)
    pc = {r["label"]: r for r in rep["per_class"]}
    assert pc["a"]["precision"] == pytest.approx(2 / 3) and pc["a"]["recall"] == pytest.approx(2 / 3)
    assert pc["b"]["precision"] == pytest.approx(2 / 3) and pc["b"]["recall"] == pytest.approx(1.0)
    assert pc["c"]["f1"] == 0.0
    assert rep["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0) / 3)
    assert rep["confusion_matrix"] == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]


def test_selective_metrics_reject_low_confidence():
    probs = np.array([[0.9, 0.1], [0.55, 0.45], [0.2, 0.8]])
    y = np.array([0, 1, 1])
    rows = selective_metrics(probs, y, [0.5, 0.7])
    assert rows[0]["coverage"] == 1.0 and rows[0]["selective_accuracy"] == pytest.approx(2 / 3)
    assert rows[1]["coverage"] == pytest.approx(2 / 3) and rows[1]["selective_accuracy"] == 1.0
    assert recommend_threshold(rows, 0.9) == 0.7


def test_end_to_end_train_export_evaluate(synthetic_dir, tmp_path):
    """Synthetic run: proves training, ONNX export, parity and ONNX re-evaluation work together.
    The accuracy on synthetic data says nothing about ISL recognition."""
    from ai.evaluation.evaluate import evaluate
    from ai.training.train import build_parser, train

    args: Namespace = build_parser().parse_args([
        "--raw-dir", str(synthetic_dir), "--no-vocab", "--out-dir", str(tmp_path), "--synthetic",
        "--epochs", "12", "--aug-copies", "1", "--version", "pytest-syn", "--threads", "1"])
    out = train(args)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    ev = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
    assert meta["synthetic"] is True and meta["feature_dim"] == 147 and meta["sequence_length"] == 30
    assert meta["labels"] == ["SYN_00", "SYN_01", "SYN_02", "SYN_03"]
    assert meta["onnx_parity_max_abs_diff"] < 1e-4
    assert 0.5 <= meta["recommended_threshold"] <= 0.95
    assert ev["test"]["num_samples"] == len(json.loads((out / "splits.json").read_text(encoding="utf-8"))["test"])
    # Re-evaluating the exported ONNX artifact reproduces the PyTorch test accuracy.
    rep = evaluate(out, synthetic_dir, "test")
    assert rep["accuracy"] == pytest.approx(ev["test"]["accuracy"], abs=1e-9)
    assert (out / "confusion_matrix_test.csv").exists()


def test_split_never_drops_a_sign_only_one_signer_performed():
    """One person's own recordings mixed with a many-signer public dataset: that person stays in training."""
    from ai.training.dataset import make_split
    samples = [{"id": f"e{i}{lab}", "label": lab, "participant_id": f"EMG{i:02d}"}
               for i in range(26) for lab in ("DOCTOR", "HELP", "PAIN")]
    samples += [{"id": f"u{j}", "label": "HELLO", "participant_id": "P01"} for j in range(15)]
    for seed in range(10):
        split = make_split(samples, seed=seed)
        assert "P01" in split.participants["train"]
        assert split.participants["test"] and split.participants["val"]
        assert any("HELLO" in w for w in split.warnings)  # no held-out signer for HELLO: reported, not hidden
