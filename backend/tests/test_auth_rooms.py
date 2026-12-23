"""Health, authentication, preferences, rooms, ICE and call history."""

from __future__ import annotations

import base64
import hashlib
import hmac

import jwt
import pytest

from app.core.config import get_settings
from app.core.security import create_room_token, decode_token, hash_password, verify_password
from tests.conftest import register


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] == "ok" and body["active_model"] is None


def test_password_hashing():
    h = hash_password("secret123")
    assert h != "secret123" and h.startswith("$2")
    assert verify_password("secret123", h) and not verify_password("secret124", h)


def test_register_login_me(client):
    headers, user = register(client, email="Alice@Example.com", name="  Alice   K ")
    assert user["email"] == "alice@example.com" and user["display_name"] == "Alice K"
    r = client.post("/api/auth/login", json={"email": "alice@example.com", "password": "secret123"})
    assert r.status_code == 200
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {r.json()['access_token']}"})
    assert me.status_code == 200 and me.json()["id"] == user["id"]
    assert "password_hash" not in me.json()


def test_auth_failures(client):
    register(client, email="bob@example.com")
    assert client.post("/api/auth/register", json={"email": "bob@example.com", "password": "secret123",
                                                   "display_name": "B"}).status_code == 409
    assert client.post("/api/auth/login", json={"email": "bob@example.com", "password": "wrong999"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "x"}).status_code == 401
    weak = client.post("/api/auth/register", json={"email": "c@example.com", "password": "short", "display_name": "C"})
    assert weak.status_code == 422
    letters_only = client.post("/api/auth/register", json={"email": "d@example.com", "password": "abcdefghij",
                                                           "display_name": "D"})
    assert letters_only.status_code == 422
    bad_name = client.post("/api/auth/register", json={"email": "e@example.com", "password": "secret123",
                                                       "display_name": "<script>"})
    assert bad_name.status_code == 422
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-token"}).status_code == 401


def test_room_token_cannot_be_used_as_access_token(client, user):
    _, u = user
    token = create_room_token(u["id"], "x", "abc-defg-hij", "host")
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_tampered_token_rejected(client, user):
    forged = jwt.encode({"sub": str(user[1]["id"]), "typ": "access", "iss": "signbridge-api", "iat": 0,
                         "exp": 9999999999}, "wrong-secret-" + "y" * 32, algorithm="HS256")
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_login_rate_limited(client):
    register(client, email="rate@example.com")
    from app.core.ratelimit import limiter
    limiter.reset()  # registration shares the auth bucket
    codes = [client.post("/api/auth/login", json={"email": "rate@example.com", "password": "bad"}).status_code
             for _ in range(12)]
    assert codes[:10] == [401] * 10 and codes[-1] == 429


def test_preferences_defaults_and_validation(client, user):
    h, _ = user
    prefs = client.get("/api/preferences", headers=h).json()
    assert prefs["save_captions"] is False and prefs["ai_enabled"] is True and prefs["target_fps"] == 8
    r = client.patch("/api/preferences", headers=h, json={"theme": "dark", "speech_rate": 1.4})
    assert r.status_code == 200 and r.json()["theme"] == "dark" and r.json()["speech_rate"] == 1.4
    assert client.get("/api/preferences", headers=h).json()["theme"] == "dark"
    assert client.patch("/api/preferences", headers=h, json={"target_fps": 100}).status_code == 422
    assert client.patch("/api/preferences", headers=h, json={"unknown_key": 1}).status_code == 422


def test_room_lifecycle(client, user, other_user):
    h1, u1 = user
    h2, _ = other_user
    r = client.post("/api/rooms", headers=h1, json={"title": "Demo"})
    assert r.status_code == 201
    room = r.json()
    import re
    assert re.match(r"^[a-z]{3}-[a-z]{4}-[a-z]{3}$", room["id"])

    j1 = client.post(f"/api/rooms/{room['id']}/join", headers=h1).json()
    j2 = client.post(f"/api/rooms/{room['id']}/join", headers=h2).json()
    assert j1["role"] == "host" and j2["role"] == "guest"
    claims = decode_token(j2["room_token"], "room")
    assert claims["room"] == room["id"] and claims["role"] == "guest" and claims["name"] == "Other User"
    assert j1["ice_servers"][0]["urls"][0].startswith("stun:")
    with pytest.raises(jwt.InvalidTokenError):
        decode_token(j2["room_token"], "access")

    assert client.post(f"/api/rooms/{room['id']}/end", headers=h2).status_code == 403
    assert client.post(f"/api/rooms/{room['id']}/end", headers=h1).status_code == 200
    assert client.post(f"/api/rooms/{room['id']}/join", headers=h2).status_code == 410
    assert client.get("/api/rooms/zzz-zzzz-zzz", headers=h1).status_code == 404
    assert client.get("/api/rooms/../../etc", headers=h1).status_code == 404
    assert client.post("/api/rooms", json={}).status_code == 401


def test_turn_rest_credentials(client, user, monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "turn_urls", "turn:turn.example.com:3478")
    monkeypatch.setattr(s, "turn_secret", "coturn-shared-secret")
    servers = client.get("/api/rtc/ice-servers", headers=user[0]).json()
    turn = servers[-1]
    assert turn["urls"] == ["turn:turn.example.com:3478"]
    expected = base64.b64encode(hmac.new(b"coturn-shared-secret", turn["username"].encode(), hashlib.sha1).digest())
    assert turn["credential"] == expected.decode()
    assert turn["username"].endswith(f":{user[1]['id']}")


def test_call_history_and_caption_privacy(client, user, other_user):
    h, _ = user
    room = client.post("/api/rooms", headers=h, json={}).json()
    call = client.post("/api/calls", headers=h, json={"room_id": room["id"]}).json()
    caption = {"direction": "sent", "text": "Hello.", "glosses": ["HELLO"], "confidence": 0.91}

    # caption history is OFF by default -> nothing stored
    r = client.post(f"/api/calls/{call['id']}/captions", headers=h, json=caption)
    assert r.json()["stored"] is False
    client.patch("/api/preferences", headers=h, json={"save_captions": True})
    assert client.post(f"/api/calls/{call['id']}/captions", headers=h, json=caption).json()["stored"] is True

    r = client.patch(f"/api/calls/{call['id']}", headers=h, json={
        "ended": True, "peer_name": "Other", "stats": {"duration_seconds": 42.5, "avg_inference_ms": 1.2}})
    assert r.status_code == 200 and r.json()["ended_at"] is not None
    history = client.get("/api/calls", headers=h).json()
    assert history[0]["id"] == call["id"] and history[0]["caption_count"] == 1
    detail = client.get(f"/api/calls/{call['id']}", headers=h).json()
    assert detail["captions"][0]["text"] == "Hello." and detail["stats"]["duration_seconds"] == 42.5

    # another user cannot see or modify it
    h2, _ = other_user
    assert client.get(f"/api/calls/{call['id']}", headers=h2).status_code == 404
    assert client.post(f"/api/calls/{call['id']}/captions", headers=h2, json=caption).status_code == 404
    assert client.patch(f"/api/calls/{call['id']}", headers=h, json={"stats": {"bogus": 1}}).status_code == 422

    assert client.delete("/api/calls?captions_only=true", headers=h).status_code == 204
    assert client.get(f"/api/calls/{call['id']}", headers=h).json()["captions"] == []
    assert client.delete("/api/calls", headers=h).status_code == 204
    assert client.get("/api/calls", headers=h).json() == []


def test_account_deletion(client):
    h, _ = register(client)
    assert client.delete("/api/auth/me", headers=h).status_code == 204
    assert client.get("/api/auth/me", headers=h).status_code == 401
