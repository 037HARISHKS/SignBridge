"""Test configuration: isolated temp database, dataset and model folders."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="signbridge-test-"))
os.environ.update({
    "APP_ENV": "test",
    "JWT_SECRET": "test-secret-" + "x" * 40,
    "DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",  # forward slashes: also valid on Windows
    "DATASET_DIR": str(_TMP / "dataset"),
    "MODELS_DIR": str(_TMP / "models"),
    "PRETRAINED_DIR": str(_TMP / "pretrained"),  # not the repository's built-in models
    "ADMIN_EMAILS": "admin@example.com",
    "OLLAMA_URL": "",
    "TURN_URLS": "",
    "TURN_SECRET": "",
})

import itertools  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.ratelimit import limiter  # noqa: E402
from app.main import app  # noqa: E402

_counter = itertools.count()


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c
    shutil.rmtree(_TMP, ignore_errors=True)


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    limiter.reset()
    yield


@pytest.fixture
def tmp_root() -> Path:
    return _TMP


def register(client, email: str | None = None, name: str = "Test User", password: str = "secret123"):
    email = email or f"user{next(_counter)}@example.com"
    r = client.post("/api/auth/register", json={"email": email, "password": password, "display_name": name})
    assert r.status_code == 201, r.text
    data = r.json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data["user"]


@pytest.fixture
def user(client):
    return register(client)


@pytest.fixture
def other_user(client):
    return register(client, name="Other User")
