"""Rule-based gloss translation, LLM output validation and the Ollama fallback path."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.core.config import get_settings
from app.services.translation.llm import validate_refinement
from app.services.translation.rules import normalize, translate_glosses

CASES = [
    ("TOMORROW MEETING TIME WHAT", "What time is the meeting tomorrow?"),
    ("YOU NAME WHAT", "What is your name?"),
    ("NAME WHAT", "What is your name?"),
    ("HOW YOU", "How are you?"),
    ("YOU GO WHERE", "Where are you going?"),
    ("TOMORROW YOU GO WHERE", "Where will you go tomorrow?"),
    ("YESTERDAY YOU GO WHERE", "Where did you go yesterday?"),
    ("DOCTOR WHERE", "Where is the doctor?"),
    ("YOU HOME WHERE", "Where is your home?"),
    ("YOU WANT WHAT", "What do you want?"),
    ("I NOT UNDERSTAND", "I do not understand."),
    ("I UNDERSTAND NOT", "I do not understand."),
    ("I WANT WATER", "I want water."),
    ("WATER WANT", "I want water."),
    ("I HELP WANT", "I want help."),
    # emergency vocabulary (ISL emergency-words dataset)
    ("I HELP NEED", "I need help."),
    ("I PAIN", "I have pain."),
    ("I NOT PAIN", "I do not have pain."),
    ("YESTERDAY I PAIN", "I had pain yesterday."),
    ("PLEASE DOCTOR CALL", "Please call the doctor."),
    ("ACCIDENT", "Accident!"),
    ("THIEF", "Thief!"),
    ("DOCTOR", "Doctor."),
    ("YESTERDAY I LOSE", "I lost yesterday."),
    ("I HOME GO WANT", "I want to go home."),
    ("YESTERDAY I HOME GO", "I went home yesterday."),
    ("TOMORROW I WORK GO", "I will go to work tomorrow."),
    ("I HOME GO", "I am going home."),
    ("I HELP YOU", "I help you."),
    ("TOMORROW I HELP YOU", "I will help you tomorrow."),
    ("HELP PLEASE", "Please help."),
    ("WATER PLEASE", "Water, please."),
    ("HELLO", "Hello."),
    ("THANK-YOU", "Thank you."),
    ("HELLO YOU NAME WHAT", "Hello. What is your name?"),
    ("HELLO HOW YOU", "Hello. How are you?"),
    ("SORRY I NOT UNDERSTAND", "Sorry. I do not understand."),
    ("FOOD GOOD", "Food is good."),
    ("DOCTOR GOOD", "The doctor is good."),
    ("I GOOD", "I am good."),
    ("TOMORROW MEETING", "The meeting is tomorrow."),
    ("YES", "Yes."),
    ("I FRIEND GOOD", "My friend is good."),
    ("COME", "Come."),
    ("YOU COME WHERE", "Where are you coming?"),
]


@pytest.mark.parametrize("glosses,expected", CASES)
def test_rule_translation(glosses, expected):
    assert translate_glosses(glosses.split()).text == expected


def test_normalize_removes_duplicates_aliases_and_special_labels():
    assert normalize(["hello", "HELLO", "_background", "ME", "thanks"]) == ["HELLO", "I", "THANK-YOU"]


def test_unknown_gloss_is_kept_not_invented():
    r = translate_glosses(["I", "WANT", "CHAI"])
    assert r.text == "I want the chai." and r.unknown == ["CHAI"]


def test_empty_input():
    assert translate_glosses([]).text == "" and translate_glosses(["_background"]).rule == "empty"


def test_translate_endpoint_uses_rules_and_reports_llm_unavailable(client, user):
    r = client.post("/api/translate", headers=user[0], json={"glosses": ["tomorrow", "meeting", "time", "what"],
                                                             "refine": True})
    body = r.json()
    assert r.status_code == 200 and body["text"] == "What time is the meeting tomorrow?"
    assert body["source"] == "rules" and body["llm_attempted"] is True
    assert "not configured" in body["llm_rejected_reason"]
    assert body["glosses"] == ["TOMORROW", "MEETING", "TIME", "WHAT"]
    bad = client.post("/api/translate", headers=user[0], json={"glosses": ["DROP TABLE;"]})
    assert bad.status_code == 422
    status = client.get("/api/translate/status", headers=user[0]).json()
    assert status == {"rules": True, "llm_configured": False, "llm_available": False, "llm_model": None}


@pytest.mark.parametrize("output,ok", [
    ("What time is the meeting tomorrow?", True),
    ("At what time is tomorrow's meeting?", True),
    ("What time is the meeting with the doctor tomorrow?", False),   # invented "doctor"
    ("What time is it?", False),                                      # dropped "meeting" / "tomorrow"
    ("", False),
])
def test_llm_validation(output, ok):
    reason = validate_refinement(["TOMORROW", "MEETING", "TIME", "WHAT"], output)
    assert (reason is None) == ok, reason


class _FakeOllama(BaseHTTPRequestHandler):
    reply = ""

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        body = json.dumps({"response": _FakeOllama.reply}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture
def fake_ollama(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(get_settings(), "ollama_url", f"http://127.0.0.1:{server.server_port}")
    yield _FakeOllama
    server.shutdown()


def test_llm_refinement_accepted_and_rejected(client, user, fake_ollama):
    fake_ollama.reply = "At what time is tomorrow's meeting?"
    body = client.post("/api/translate", headers=user[0], json={"glosses": ["TOMORROW", "MEETING", "TIME", "WHAT"],
                                                                "refine": True}).json()
    assert body["source"] == "llm" and body["text"] == "At what time is tomorrow's meeting?"

    fake_ollama.reply = "What time is the board meeting in Chennai tomorrow?"  # hallucinated details
    body = client.post("/api/translate", headers=user[0], json={"glosses": ["TOMORROW", "MEETING", "TIME", "WHAT"],
                                                                "refine": True}).json()
    assert body["source"] == "rules" and body["text"] == "What time is the meeting tomorrow?"
    assert "added words" in body["llm_rejected_reason"]


def test_llm_unreachable_falls_back(client, user, monkeypatch):
    monkeypatch.setattr(get_settings(), "ollama_url", "http://127.0.0.1:9")  # nothing listens on port 9
    body = client.post("/api/translate", headers=user[0], json={"glosses": ["I", "WANT", "WATER"],
                                                                "refine": True}).json()
    assert body["source"] == "rules" and body["text"] == "I want water."
    assert body["llm_rejected_reason"].startswith("Ollama unavailable")
