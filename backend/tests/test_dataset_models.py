"""Dataset collection API (incl. compatibility with the training loader) and model registry."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from ai.training.dataset import load_dataset, validate_sample
from tests.conftest import register

ROOT = Path(__file__).resolve().parents[2]


def sample_payload(label: str = "HELLO", participant: str = "P01", consent: bool = True) -> dict:
    rng = random.Random(0)
    frames = []
    for i in range(20):
        hand = [[0.4 + rng.uniform(-0.05, 0.05), 0.5 + rng.uniform(-0.05, 0.05), 0.0] for _ in range(21)]
        pose = [[0.5, 0.3, 0.0, 0.99], [0.62, 0.5, 0.0, 0.99], [0.38, 0.5, 0.0, 0.99], [0.66, 0.68, 0.0, 0.9],
                [0.34, 0.68, 0.0, 0.9], [0.6, 0.8, 0.0, 0.8], [0.4, 0.8, 0.0, 0.8]]
        frames.append({"t": i * 100.0, "lh": None, "rh": hand, "pose": pose})
    return {"label": label, "participant_id": participant, "consent": consent, "feature_spec": "fs-1",
            "metadata": {"width": 640, "height": 480, "duration_ms": 2000, "fps": 10.0}, "frames": frames}


def test_sample_upload_list_patch_delete(client, user, other_user, tmp_root):
    h, u = user
    r = client.post("/api/dataset/samples", headers=h, json=sample_payload())
    assert r.status_code == 201, r.text
    s = r.json()
    assert s["label"] == "HELLO" and s["num_frames"] == 20 and s["hand_presence_ratio"] == 1.0

    # the stored file is exactly what the training pipeline expects
    stored = json.loads((tmp_root / "dataset" / f"{s['id']}.json").read_text())
    assert validate_sample(stored) == []
    assert stored["recorded_by"] == u["id"] and stored["consent"] is True
    assert len(load_dataset(tmp_root / "dataset", ROOT / "ai/dataset/annotations/vocabulary.json").valid) >= 1

    listed = client.get("/api/dataset/samples?label=HELLO", headers=h).json()
    assert any(x["id"] == s["id"] for x in listed)
    stats = client.get("/api/dataset/stats", headers=h).json()
    assert stats["per_label"]["HELLO"] >= 1 and stats["matrix"]["HELLO"]["P01"] >= 1

    h2, _ = other_user
    assert client.patch(f"/api/dataset/samples/{s['id']}", headers=h2, json={"quality": "bad"}).status_code == 403
    assert client.delete(f"/api/dataset/samples/{s['id']}", headers=h2).status_code == 403
    r = client.patch(f"/api/dataset/samples/{s['id']}", headers=h, json={"quality": "bad", "notes": "blurry"})
    assert r.status_code == 200 and r.json()["quality"] == "bad"
    assert client.patch(f"/api/dataset/samples/{s['id']}", headers=h, json={"label": "NOPE"}).status_code == 422
    assert client.delete(f"/api/dataset/samples/{s['id']}", headers=h).status_code == 204
    assert client.get(f"/api/dataset/samples/{s['id']}", headers=h).status_code == 404
    assert client.get("/api/dataset/samples/../../etc/passwd", headers=h).status_code == 404


def test_sample_validation(client, user):
    h, _ = user
    assert client.post("/api/dataset/samples", headers=h, json=sample_payload(consent=False)).status_code == 422
    assert client.post("/api/dataset/samples", headers=h, json=sample_payload(label="NOT_A_SIGN")).status_code == 422
    assert client.post("/api/dataset/samples", headers=h,
                       json=sample_payload(participant="Jane Doe <x>")).status_code == 422
    bad = sample_payload()
    bad["frames"][2]["rh"] = bad["frames"][2]["rh"][:20]
    assert client.post("/api/dataset/samples", headers=h, json=bad).status_code == 422
    unordered = sample_payload()
    unordered["frames"][5]["t"] = 50.0
    assert client.post("/api/dataset/samples", headers=h, json=unordered).status_code == 422
    nan = sample_payload()
    nan["frames"][0]["rh"][0][0] = float("nan")
    r = client.post("/api/dataset/samples", headers=h, content=json.dumps(nan).replace("NaN", "1e999"),
                    )
    assert r.status_code in (422, 400)
    assert client.post("/api/dataset/samples", json=sample_payload()).status_code == 401


def test_vocabulary_endpoint(client, user):
    v = client.get("/api/vocabulary", headers=user[0]).json()
    glosses = [s["gloss"] for s in v["signs"]]
    assert len([g for g in glosses if not g.startswith("_")]) == 36 and "_background" in glosses
    assert all("samples" in s and "in_active_model" in s for s in v["signs"])


def _install_model(tmp_root: Path, version: str, synthetic: bool, created_at: str = "2026-01-01T00:00:00+00:00",
                   labels: list[str] | None = None, where: str = "models") -> None:
    folder = tmp_root / where / version
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "shared/fixtures/model_fixture/model.onnx", folder / "model.onnx")
    meta = {"version": version, "created_at": created_at, "synthetic": synthetic,
            "labels": labels or ["A", "B", "C", "D", "E"], "metrics_summary": {"test_accuracy": 0.5},
            "input_name": "landmarks", "output_name": "probs", "sequence_length": 30, "feature_dim": 147}
    (folder / "metadata.json").write_text(json.dumps(meta))
    (folder / "evaluation.json").write_text(json.dumps({"labels": meta["labels"]}))


def test_model_registry(client, user, tmp_root):
    h, _ = user
    assert client.get("/api/models/active/metadata", headers=h).status_code == 404

    _install_model(tmp_root, "syn-model", synthetic=True)
    models = client.post("/api/models/rescan", headers=h).json()
    assert [m["version"] for m in models] == ["syn-model"]
    assert models[0]["is_active"] is False  # synthetic models are never auto-activated
    assert client.get("/api/models/active/metadata", headers=h).status_code == 404

    _install_model(tmp_root, "real-model", synthetic=False)
    models = {m["version"]: m for m in client.get("/api/models", headers=h).json()}
    assert models["real-model"]["is_active"] is True
    meta = client.get("/api/models/active/metadata", headers=h).json()
    assert meta["version"] == "real-model" and meta["is_active"] is True
    onnx = client.get("/api/models/real-model/files/model.onnx", headers=h)
    assert onnx.status_code == 200 and onnx.content[:2] == (ROOT / "shared/fixtures/model_fixture/model.onnx").read_bytes()[:2]
    assert client.get("/api/models/real-model/files/..%2F..%2Fsecret", headers=h).status_code == 404
    assert client.get("/api/models/real-model/files/train.py", headers=h).status_code == 404

    # activation is admin-only
    assert client.post("/api/models/syn-model/activate", headers=h).status_code == 403
    admin_h, _ = register(client, email="admin@example.com")
    r = client.post("/api/models/syn-model/activate", headers=admin_h)
    assert r.status_code == 200 and r.json()["is_active"] is True
    assert client.get("/api/models/active/metadata", headers=h).json()["version"] == "syn-model"
    health = client.get("/api/health").json()
    assert health["active_model"] == "syn-model"

    shutil.rmtree(tmp_root / "models")
    client.post("/api/models/rescan", headers=h)
    assert client.get("/api/models/active/metadata", headers=h).status_code == 404


def test_retrained_model_becomes_active(client, user, tmp_root):
    """Regression: training a new sign made a second model, but the first stayed active."""
    h, _ = user
    shutil.rmtree(tmp_root / "models", ignore_errors=True)
    active = lambda: client.get("/api/models/active/metadata", headers=h).json()["version"]  # noqa: E731

    _install_model(tmp_root, "isl-gru-1", False, "2027-01-01T13:08:20+00:00", ["HELLO", "I"])
    assert active() == "isl-gru-1"
    _install_model(tmp_root, "isl-gru-2", False, "2027-01-01T14:00:00+00:00", ["HELLO", "I", "THANK-YOU"])
    assert active() == "isl-gru-2"  # picked up without visiting the Model page
    assert client.get("/api/health").json()["active_model"] == "isl-gru-2"

    # a manual choice of an older model sticks across rescans...
    r = client.post("/api/auth/login", json={"email": "admin@example.com", "password": "secret123"})
    if r.status_code != 200:  # this test may run on its own, before test_model_registry created the admin
        admin_h, _ = register(client, email="admin@example.com")
    else:
        admin_h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.post("/api/models/isl-gru-1/activate", headers=admin_h).status_code == 200
    client.post("/api/models/rescan", headers=h)
    assert active() == "isl-gru-1"
    # ...until the next training run
    _install_model(tmp_root, "isl-gru-3", False, "2027-01-01T15:00:00+00:00")
    assert active() == "isl-gru-3"
    # an older model copied in later, or a synthetic one, does not take over
    _install_model(tmp_root, "isl-gru-0", False, "2026-06-01T00:00:00+00:00")
    _install_model(tmp_root, "syn-new", True, "2027-02-01T00:00:00+00:00")
    assert active() == "isl-gru-3"
    shutil.rmtree(tmp_root / "models")
    client.post("/api/models/rescan", headers=h)


def test_builtin_model_used_until_a_local_one_exists(client, user, tmp_root):
    h, _ = user
    for d in ("models", "pretrained"):
        shutil.rmtree(tmp_root / d, ignore_errors=True)
    client.post("/api/models/rescan", headers=h)
    meta = lambda: client.get("/api/models/active/metadata", headers=h).json()  # noqa: E731

    # fresh install: only the built-in model exists -> it is used
    _install_model(tmp_root, "starter-1", False, "2027-01-01T10:00:00+00:00", ["DOCTOR", "HELP"], where="pretrained")
    assert meta()["version"] == "starter-1" and meta()["pretrained"] is True
    assert client.get("/api/models/starter-1/files/model.onnx", headers=h).status_code == 200

    # training locally replaces it, even if the local model is older than the built-in one
    _install_model(tmp_root, "local-1", False, "2026-12-01T10:00:00+00:00", ["HELLO"])
    assert meta()["version"] == "local-1" and meta()["pretrained"] is False

    # a newer built-in model (git pull) never replaces a local model
    _install_model(tmp_root, "starter-2", False, "2027-02-01T10:00:00+00:00", where="pretrained")
    assert meta()["version"] == "local-1"

    # deleting the local models falls back to the newest built-in model
    shutil.rmtree(tmp_root / "models")
    assert meta()["version"] == "starter-2"
    for d in ("models", "pretrained"):
        shutil.rmtree(tmp_root / d, ignore_errors=True)
    client.post("/api/models/rescan", headers=h)
