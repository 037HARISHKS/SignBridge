"""Translation entry point: rules first, optional LLM polish, rules as the fallback."""

from __future__ import annotations

from app.schemas import TranslateOut

from . import llm
from .rules import translate_glosses


async def translate(glosses: list[str], refine: bool = False) -> TranslateOut:
    result = translate_glosses(glosses)
    out = TranslateOut(text=result.text, glosses=glosses, tokens=result.tokens, rule=result.rule, source="rules",
                       unknown_glosses=result.unknown)
    if refine and result.text:
        out.llm_attempted = True
        refined, reason = await llm.refine(result.tokens, result.text)
        if refined:
            out.text, out.source = refined, "llm"
        else:
            out.llm_rejected_reason = reason
    return out
