"""Deterministic ISL gloss -> English rule engine.

ISL word order differs from English: time words usually come first, question
words last, the verb late (roughly time-topic-comment, SOV) and copulas /
articles are not signed. Examples::

    TOMORROW MEETING TIME WHAT   -> What time is the meeting tomorrow?
    YOU NAME WHAT                -> What is your name?
    I NOT UNDERSTAND             -> I do not understand.
    YESTERDAY I HOME GO          -> I went home yesterday.

The engine only rearranges and inflects what was signed and adds function
words (articles, auxiliaries, punctuation). It never adds content words, so its
output is always traceable to the recognised glosses. Non-manual markers
(facial grammar, e.g. yes/no questions) are not recognised by the current
system, so yes/no questions are rendered as statements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .lexicon import (ALIASES, BARE_DESTINATIONS, MASS_OR_BARE, MOTION_VERBS, POSSESSABLE, Entry, load_lexicon,
                      verb_form)

SOCIAL_TEXT = {"HELLO": "Hello", "THANK-YOU": "Thank you", "SORRY": "Sorry", "YES": "Yes", "NO": "No",
               "GOOD": "Good"}
TRAILING_SOCIAL = {"HELLO", "THANK-YOU", "SORRY"}
PAST_MARKERS = {"YESTERDAY"}
FUTURE_MARKERS = {"TOMORROW"}
OBJECT_CASE = {"I": "me", "we": "us", "he": "him", "she": "her", "they": "them"}
POSSESSIVE = {"I": "my", "you": "your", "we": "our", "he": "his", "she": "her", "they": "their"}
SUBJECT_INFERRED_I = {"want", "need", "understand", "know", "like"}
# Nouns that are "had", not "been": "I PAIN" -> "I have pain".
HAVE_NOUNS = {"pain", "fever", "headache", "problem"}
# Single-noun utterances said as an alert: "THIEF" -> "Thief!"
EXCLAIM_NOUNS = {"accident", "thief", "fire"}


@dataclass
class RuleResult:
    text: str
    rule: str
    tokens: list[str]
    unknown: list[str] = field(default_factory=list)


def normalize(glosses: list[str]) -> list[str]:
    """Upper-case, apply aliases, drop special labels and consecutive duplicates."""
    out: list[str] = []
    for g in glosses:
        g = g.strip().upper().replace(" ", "-")
        g = ALIASES.get(g, g)
        if not g or g.startswith("_"):
            continue
        if out and out[-1] == g:
            continue
        out.append(g)
    return out


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _be(subject: str | None, tense: str) -> str:
    if tense == "future":
        return "will be"
    if subject == "I":
        return "was" if tense == "past" else "am"
    if subject in ("you", "we", "they"):
        return "were" if tense == "past" else "are"
    return "was" if tense == "past" else "is"


def _do(subject: str | None, tense: str) -> str:
    if tense == "past":
        return "did"
    if tense == "future":
        return "will"
    return "do" if subject in (None, "I", "you", "we", "they") else "does"


def _present(verb: str, subject: str | None) -> str:
    return verb if subject in ("I", "you", "we", "they") else verb_form(verb, "third")


class _Clause:
    def __init__(self, entries: list[Entry]):
        self.time = [e for e in entries if e.pos == "time"]
        rest = [e for e in entries if e.pos != "time"]
        self.wh = next((e for e in rest if e.pos == "wh"), None)
        self.negated = any(e.pos == "negation" or e.gloss == "NO" for e in rest)
        self.items = [e for e in rest if e.pos != "negation" and e.gloss != "NO" and e is not self.wh
                      and e.pos not in ("greeting", "particle", "response")]
        glosses = {e.gloss for e in self.time}
        self.tense = "past" if glosses & PAST_MARKERS else "future" if glosses & FUTURE_MARKERS else "present"
        self.time_text = (" " + " ".join(e.english for e in self.time)) if self.time else ""
        self.verbs = [e for e in self.items if e.pos == "verb"]
        self.adjs = [e for e in self.items if e.pos == "adjective"]
        self.subject: str | None = None
        self.object_pronouns: list[str] = []
        self.nps: list[str] = []
        self._noun_phrases()

    def _noun_phrases(self) -> None:
        has_verb = bool(self.verbs)
        pending_possessor: str | None = None
        for i, e in enumerate(self.items):
            if e.pos == "pronoun":
                nxt = self.items[i + 1] if i + 1 < len(self.items) else None
                possessive = (nxt is not None and nxt.pos == "noun" and nxt.english in POSSESSABLE
                              and (not has_verb or self.subject is not None))
                if possessive:
                    pending_possessor = e.english
                elif self.subject is None:
                    self.subject = e.english
                else:
                    self.object_pronouns.append(OBJECT_CASE.get(e.english, e.english))
            elif e.pos in ("noun", "unknown"):
                self.nps.append(self._np(e.english, pending_possessor))
                pending_possessor = None

    def _np(self, word: str, possessor: str | None) -> str:
        if possessor:
            return f"{POSSESSIVE.get(possessor, possessor)} {word}"
        if word in MASS_OR_BARE:
            return word
        return f"the {word}"

    def objects_after(self, verb: str | None) -> str:
        parts: list[str] = list(self.object_pronouns)
        for np in self.nps:
            if verb in MOTION_VERBS and np not in BARE_DESTINATIONS:
                parts.append("to " + np)  # "go to work", "come to the meeting" (but "go home")
            else:
                parts.append(np)
        return (" " + " and ".join(parts)) if parts else ""


def _wh_clause(c: _Clause) -> tuple[str, str]:
    wh = c.wh.english
    Wh = _cap(wh)
    t = c.time_text
    nouns = [e.english for e in c.items if e.pos == "noun"]

    if wh == "what" and "time" in nouns and not c.verbs:
        others = [np for np in c.nps if not np.endswith("time")]
        be = "was" if c.tense == "past" else "is"
        if others:
            return f"What time {be} {others[0]}{t}?", "wh-what-time"
        return f"What time {be} it{t}?", "wh-what-time"
    if wh == "what" and "name" in nouns and not c.verbs:
        np = next(n for n in c.nps if n.endswith("name"))
        if np == "the name":
            np = f"{POSSESSIVE.get(c.subject or 'you', 'your')} name"
        return f"What is {np}?", "wh-what-name"

    subject = c.subject
    if c.verbs:
        verb = c.verbs[0].english
        subj = subject or "you"
        objs = c.objects_after(verb)
        if c.negated:
            aux = _do(subj, c.tense)
            return f"{Wh} {aux} {subj} not {verb}{objs}{t}?", "wh-verb-neg"
        if verb in MOTION_VERBS and c.tense == "present":
            return f"{Wh} {_be(subj, 'present')} {subj} {verb_form(verb, 'ing')}{objs}{t}?", "wh-motion"
        aux = _do(subj, c.tense)
        return f"{Wh} {aux} {subj} {verb}{objs}{t}?", "wh-verb"
    if c.nps:
        be = _be(None, c.tense) if c.tense != "future" else "will be"
        if c.tense == "future":
            return f"{Wh} will {c.nps[0]} be{t}?", "wh-noun"
        return f"{Wh} {be} {c.nps[0]}{t}?", "wh-noun"
    if subject:
        if c.adjs:
            return f"{Wh} {_be(subject, c.tense)} {subject} {c.adjs[0].english}{t}?", "wh-subject-adj"
        return f"{Wh} {_be(subject, c.tense)} {subject}{t}?", "wh-subject"
    return f"{Wh}{t}?", "wh-bare"


def _statement(c: _Clause, please: bool) -> tuple[str, str]:
    t = c.time_text
    if c.verbs:
        verbs = [v.english for v in c.verbs]
        subj = c.subject
        main = verbs[0]
        infinitive = None
        modal = next((m for m in ("want", "need") if m in verbs), None)
        if modal and len(verbs) > 1:
            main = modal
            other = next(v for v in verbs if v != modal)
            if other == "help" and not c.nps and not c.object_pronouns:
                c.nps.append("help")  # "HELP WANT" -> "want help", "I HELP NEED" -> "I need help"
            else:
                infinitive = other
        if subj is None and main in SUBJECT_INFERRED_I:
            subj = "I"
        objs = c.objects_after(infinitive or main)
        tail = (f" to {infinitive}" if infinitive else "") + objs + t
        if subj is None:  # imperative / request
            verb = main
            if c.negated:
                return f"Do not {verb}{tail}.", "imperative-neg"
            text = f"{verb}{tail}"
            return (f"Please {text}." if please else f"{_cap(text)}."), "imperative"
        if c.negated:
            return f"{subj} {_do(subj, c.tense)} not {main}{tail}.", "statement-neg"
        if c.tense == "past":
            return f"{subj} {verb_form(main, 'past')}{tail}.", "statement-past"
        if c.tense == "future":
            return f"{subj} will {main}{tail}.", "statement-future"
        if main in MOTION_VERBS and not infinitive:
            return f"{subj} {_be(subj, 'present')} {verb_form(main, 'ing')}{tail}.", "statement-motion"
        return f"{subj} {_present(main, subj)}{tail}.", "statement"

    if c.adjs:
        adj = c.adjs[0].english
        subj_word = c.subject or (c.nps[0] if c.nps else None)
        if subj_word is None:
            return f"{'Not ' + adj if c.negated else _cap(adj)}{t}.", "adjective-bare"
        be = _be(c.subject if c.subject else None, c.tense)
        neg = " not" if c.negated else ""
        if be == "will be":
            return f"{subj_word} will{neg} be {adj}{t}.", "adjective-predicate"
        return f"{subj_word} {be}{neg} {adj}{t}.", "adjective-predicate"

    if c.nps and c.subject:
        # pronoun + noun, no verb: "I PAIN" -> "I have pain.", "YOU DOCTOR" -> "You are a doctor."
        np = c.nps[0]
        noun = np[4:] if np.startswith("the ") else np
        neg = " not" if c.negated else ""
        if noun in HAVE_NOUNS:
            if c.tense == "past":
                return f"{c.subject} {'did not have' if c.negated else 'had'} {noun}{t}.", "subject-have"
            if c.tense == "future":
                return f"{c.subject} will{neg} have {noun}{t}.", "subject-have"
            have = "have" if c.subject in ("I", "you", "we", "they") else "has"
            return (f"{c.subject} {_do(c.subject, 'present')} not have {noun}{t}." if c.negated
                    else f"{c.subject} {have} {noun}{t}."), "subject-have"
        if np.startswith("the "):
            np = ("an " if noun[:1] in "aeiou" else "a ") + noun
        be = _be(c.subject, c.tense)
        if be == "will be":
            return f"{c.subject} will{neg} be {np}{t}.", "subject-noun"
        return f"{c.subject} {be}{neg} {np}{t}.", "subject-noun"

    if c.nps:
        if len(c.nps) == 1 and not c.time and not c.negated and not please and c.nps[0].startswith("the "):
            # a single noun on its own is an exclamation/label, not "the accident"
            return f"{_cap(c.nps[0][4:])}!" if c.nps[0][4:] in EXCLAIM_NOUNS else f"{_cap(c.nps[0][4:])}.", "noun-single"
        if len(c.nps) == 1 and c.time:
            np = c.nps[0]
            be = {"past": "was", "future": "is", "present": "is"}[c.tense]
            return f"{np} {be}{t}.", "noun-time"
        phrase = " and ".join(c.nps)
        if c.negated:
            return f"No {phrase}{t}.", "noun-neg"
        return (f"{phrase}, please." if please else f"{phrase}{t}."), "noun-phrase"

    if c.subject:
        return f"{c.subject}{t}.", "pronoun-only"
    if c.time:
        return f"{c.time_text.strip()}.", "time-only"
    return "", "none"


def translate_glosses(glosses: list[str]) -> RuleResult:
    tokens = normalize(glosses)
    if not tokens:
        return RuleResult("", "empty", [])
    lex = load_lexicon()
    unknown = [g for g in tokens if g not in lex]
    core = tokens[:]
    lead: list[str] = []
    trail: list[str] = []
    while core and core[0] in SOCIAL_TEXT and (len(core) == 1 or core[0] != "GOOD"):
        lead.append(core.pop(0))
    while core and core[-1] in TRAILING_SOCIAL:
        trail.insert(0, core.pop())
    please = "PLEASE" in core
    core = [g for g in core if g != "PLEASE"]

    sentences: list[str] = [SOCIAL_TEXT[g] + "." for g in lead]
    rules: list[str] = ["social"] if lead else []
    if core:
        entries = [lex.get(g) or Entry(g, g.lower().replace("-", " "), "unknown") for g in core]
        clause = _Clause(entries)
        if clause.wh is not None:
            text, rule = _wh_clause(clause)
        else:
            text, rule = _statement(clause, please)
            if please and rule not in ("imperative", "noun-phrase") and text:
                text = text[:-1] + ", please" + text[-1]
        if text:
            sentences.append(_cap(text))
            rules.append(rule)
    elif please:
        sentences.append("Please.")
        rules.append("please")
    sentences += [SOCIAL_TEXT[g] + "." for g in trail]
    if trail:
        rules.append("social")
    return RuleResult(" ".join(sentences), "+".join(rules) or "none", tokens, unknown)
