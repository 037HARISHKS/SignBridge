"""Optional sentence refinement with a small local Ollama model.

The LLM is only allowed to polish the rule-based draft. Its answer is rejected
(and the draft is used) when Ollama is not configured / not reachable / slow, or
when the answer adds a content word that was not signed or drops one that was.
The application never depends on this module working.
"""

from __future__ import annotations

import re

import httpx

from app.core.config import get_settings

from .lexicon import inflections, load_lexicon

FUNCTION_WORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", "will", "would", "shall", "do",
    "does", "did", "to", "of", "for", "at", "in", "on", "with", "and", "or", "but", "it", "it's", "this", "that",
    "there", "please", "can", "could", "may", "going", "gonna", "let", "let's", "so", "some", "any", "very",
    "my", "your", "me", "i", "you", "i'm", "you're", "have", "has", "had", "today", "now", "really", "just",
}
PROMPT = """You turn Indian Sign Language glosses into ONE short, natural English sentence.
Rules:
- Use only the meaning of the glosses. Do not add new people, places, objects, numbers or facts.
- You may add articles, auxiliary verbs, prepositions, pronoun case, tense and punctuation.
- Keep every signed concept. Reply with the sentence only, no quotes or explanations.
Glosses: {glosses}
Draft translation: {draft}
Sentence:"""


def _words(text: str) -> list[str]:
    words = []
    for w in re.findall(r"[a-z']+", text.lower()):
        w = w.strip("'")
        if w.endswith("'s"):
            w = w[:-2]  # possessive: "tomorrow's" -> "tomorrow"
        if w:
            words.append(w)
    return words


def validate_refinement(glosses: list[str], output: str) -> str | None:
    """Return None if ``output`` is faithful to ``glosses``, else the reason it is not."""
    if not output or len(output) > 200 or "\n" in output.strip():
        return "empty, too long or multi-line output"
    lex = load_lexicon()
    allowed: set[str] = set(FUNCTION_WORDS)
    required: list[set[str]] = []
    for g in glosses:
        entry = lex.get(g)
        english = entry.english if entry else g.lower().replace("-", " ")
        forms = inflections(english)
        for part in english.split():
            forms |= inflections(part)
        allowed |= forms
        if english.lower() not in FUNCTION_WORDS:
            required.append(forms)
    words = _words(output)
    extra = sorted({w for w in words if w not in allowed})
    if extra:
        return f"added words not in the signed glosses: {', '.join(extra[:5])}"
    text = " " + " ".join(words) + " "
    for forms in required:
        if not any(f" {f} " in text or (" " in f and f in text) for f in forms):
            return "dropped a signed concept"
    return None


async def ollama_available() -> bool:
    s = get_settings()
    if not s.ollama_url:
        return False
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            r = await client.get(s.ollama_url.rstrip("/") + "/api/tags")
            return r.status_code == 200
    except httpx.HTTPError:
        return False


async def refine(glosses: list[str], draft: str) -> tuple[str | None, str | None]:
    """Return (refined_text, rejection_reason). Exactly one of them is None."""
    s = get_settings()
    if not s.ollama_url:
        return None, "LLM refinement is not configured (OLLAMA_URL is empty)"
    payload = {"model": s.ollama_model, "prompt": PROMPT.format(glosses=" ".join(glosses), draft=draft),
               "stream": False, "options": {"temperature": 0, "num_predict": 60}}
    try:
        async with httpx.AsyncClient(timeout=s.ollama_timeout_seconds) as client:
            r = await client.post(s.ollama_url.rstrip("/") + "/api/generate", json=payload)
            r.raise_for_status()
            text = str(r.json().get("response", "")).strip().strip('"').strip()
    except (httpx.HTTPError, ValueError) as exc:
        return None, f"Ollama unavailable: {type(exc).__name__}"
    reason = validate_refinement(glosses, text)
    if reason:
        return None, reason
    return text, None
