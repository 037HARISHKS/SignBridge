"""Gloss lexicon: English form and part of speech for every gloss.

Built from ai/dataset/annotations/vocabulary.json plus a few common glosses so
the engine degrades gracefully when the vocabulary grows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.core.config import get_settings


@dataclass(frozen=True)
class Entry:
    gloss: str
    english: str
    pos: str  # greeting | response | particle | adjective | pronoun | noun | wh | time | verb | negation


BUILTIN: dict[str, tuple[str, str]] = {
    "ME": ("I", "pronoun"), "MY": ("I", "pronoun"), "YOUR": ("you", "pronoun"),
    "HE": ("he", "pronoun"), "SHE": ("she", "pronoun"), "WE": ("we", "pronoun"), "THEY": ("they", "pronoun"),
    "WHO": ("who", "wh"), "WHY": ("why", "wh"), "WHEN": ("when", "wh"), "WHICH": ("which", "wh"),
    "NOW": ("now", "time"), "MORNING": ("morning", "noun"), "NIGHT": ("night", "noun"),
    "EAT": ("eat", "verb"), "DRINK": ("drink", "verb"), "NEED": ("need", "verb"), "LIKE": ("like", "verb"),
    "KNOW": ("know", "verb"), "SEE": ("see", "verb"), "WAIT": ("wait", "verb"), "CALL": ("call", "verb"),
    "BAD": ("bad", "adjective"), "HAPPY": ("happy", "adjective"), "SICK": ("sick", "adjective"),
    "FINE": ("fine", "adjective"), "OK": ("okay", "adjective"),
    "SCHOOL": ("school", "noun"), "OFFICE": ("office", "noun"), "HOSPITAL": ("hospital", "noun"),
    "FAMILY": ("family", "noun"), "MOTHER": ("mother", "noun"), "FATHER": ("father", "noun"),
    "THANKS": ("thank you", "greeting"), "THANKYOU": ("thank you", "greeting"),
}
ALIASES = {"ME": "I", "MY": "I", "YOUR": "YOU", "THANKS": "THANK-YOU", "THANKYOU": "THANK-YOU"}

# Irregular / commonly used verb forms: base -> (3rd person, past, -ing)
VERB_FORMS: dict[str, tuple[str, str, str]] = {
    "go": ("goes", "went", "going"), "come": ("comes", "came", "coming"), "want": ("wants", "wanted", "wanting"),
    "help": ("helps", "helped", "helping"), "understand": ("understands", "understood", "understanding"),
    "eat": ("eats", "ate", "eating"), "drink": ("drinks", "drank", "drinking"), "need": ("needs", "needed", "needing"),
    "like": ("likes", "liked", "liking"), "know": ("knows", "knew", "knowing"), "see": ("sees", "saw", "seeing"),
    "wait": ("waits", "waited", "waiting"), "call": ("calls", "called", "calling"), "work": ("works", "worked", "working"),
    "lose": ("loses", "lost", "losing"),
}

# Nouns used without an article ("I want water", "go home").
MASS_OR_BARE = {"water", "food", "help", "home", "work", "time", "school", "office", "pain"}
# Nouns that take a possessive when preceded by a pronoun ("YOU NAME" -> "your name").
POSSESSABLE = {"name", "home", "friend", "work", "family", "mother", "father", "doctor", "office", "school"}
# Destinations after go/come: "go home", "go to work".
BARE_DESTINATIONS = {"home"}
MOTION_VERBS = {"go", "come"}
# Nouns that can act as verbs when no other verb is present (HELP, WORK).
NOUN_VERBS = {"help", "work"}


@lru_cache
def load_lexicon(path: str | None = None) -> dict[str, Entry]:
    lex: dict[str, Entry] = {g: Entry(g, e, p) for g, (e, p) in BUILTIN.items()}
    vocab_path = Path(path) if path else get_settings().vocab_path
    if vocab_path.exists():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        for s in vocab.get("signs", []):
            lex[s["gloss"]] = Entry(s["gloss"], s["english"], s["pos"])
    return lex


def verb_form(base: str, form: str) -> str:
    third, past, ing = VERB_FORMS.get(base, (None, None, None))
    if form == "base":
        return base
    if form == "third":
        return third or (base + "es" if base.endswith(("s", "sh", "ch", "x", "o")) else base + "s")
    if form == "past":
        return past or (base + "d" if base.endswith("e") else base + "ed")
    if form == "ing":
        return ing or (base[:-1] + "ing" if base.endswith("e") and not base.endswith("ee") else base + "ing")
    raise ValueError(form)


def inflections(word: str) -> set[str]:
    """All surface forms we accept for an English lemma (used to validate LLM output)."""
    w = word.lower()
    forms = {w}
    if w in VERB_FORMS or w.isalpha():
        forms |= {verb_form(w, f) for f in ("third", "past", "ing")}
    forms |= {w + "s", w + "es"}
    if w == "i":
        forms |= {"me", "my", "mine", "i'm"}
    if w == "you":
        forms |= {"your", "yours", "you're"}
    if w == "not":
        forms |= {"n't", "don't", "doesn't", "didn't", "won't", "can't", "cannot", "never"}
    if w == "thank you":
        forms |= {"thank", "thanks", "you"}
    return forms
