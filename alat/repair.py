"""Recognise "say that again" and "I didn't follow", in Arabic and English.

Neither is a question for the model. Replaying the previous line costs
nothing and is instant, where a new model turn would answer something the
visitor never asked.
"""

from __future__ import annotations

import re

_REPEAT = (
    # "عيد" on its own is a request; inside "سعيد" or in "عيد الفطر" it is not.
    r"(?:^|\s)عيد(?:ها|ي)?(?!\s*(?:الفطر|الاضحي|الأضحى|الاضحى|مبارك|سعيد))(?=\s|$|[؟?!.,،])",
    r"(?:^|\s)(?:أعد|اعد|تعيد|كرر|كررها)(?=\s|$|[؟?!.,،])",
    r"(?:كمان|مرة)\s+(?:مرة|ثانية|تانية|أخرى|اخرى)", r"ثاني مرة",
    r"ما\s?سمعت", r"لم أسمع", r"(?:وش|ايش|إيش) قلت", r"ما وصلني", r"الصوت (?:مو واضح|مقطع|يقطع)",
    r"(?:^|\s)(?:لا|ما)\s*[أا]سمع(?!ني)", r"(?:^|\s)(?:مو|مش|مب)\s*سامع",
    r"^(?:\s*(?:ألو|الو|آلو)\s*[؟?!.,،]*)+$",
    r"\b(?:say|repeat) (?:that|it)\b(?: again)?", r"\bcome again\b", r"\b(?:repeat|again) please\b",
    r"\bplease repeat\b", r"\bone more time\b", r"\bwhat did you say\b", r"^(?:pardon|sorry|what)\s*(?: me)?[?.!]*$",
    r"\b(?:didn'?t|did not|can'?t|cannot|couldn'?t) (?:hear|catch)\b",
)

_CLARIFY = (
    r"ما\s?فهمت", r"لم أفهم", r"(?:مو|مش) فاهم", r"وضّ?ح (?:لي|أكثر|اكثر)", r"بسّ?ط(?:ها|\s)", r"ما استوعبت",
    r"\b(?:didn'?t|did not|don'?t|do not) (?:understand|get (?:it|that)|follow)\b",
    r"\b(?:say|put) (?:it|that) (?:more )?simpl", r"\bin simpler (?:words|terms)\b",
)

# A turn that names a subject is a question about it, however it opens:
# "I didn't understand the Lenovo deal" needs an answer, not a replay.
_TOPIC = (
    r"آلات", r"الات", r"شراك", r"مصنع", r"مصانع", r"وظيف", r"توظيف", r"قطاع", r"استثمار", r"مورد", r"لينوفو",
    r"مصاعد", r"رئيس", r"مشروع", r"خبر", r"أخبار", r"نموذج", r"رابط",
    r"\balat\b", r"partner", r"factor", r"\bjobs?\b", r"career", r"sector", r"invest", r"supplier", r"lenovo",
    r"elevator", r"\bceo\b", r"project", r"\bnews\b", r"\bform\b", r"\blink\b", r"apply",
)

_MAX_WORDS = 9


def _hits(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def classify(text: str) -> str | None:
    """Return "repeat", "clarify", or None for a turn the model should answer."""
    stripped = (text or "").replace("’", "'").strip()
    # A long turn carries new content even if it opens with "ما فهمت".
    if not stripped or len(stripped.split()) > _MAX_WORDS or _hits(_TOPIC, stripped):
        return None
    # Clarify first: "I didn't understand, say that more simply" matches both,
    # and replaying the line that was not understood would not help.
    if _hits(_CLARIFY, stripped):
        return "clarify"
    if _hits(_REPEAT, stripped):
        return "repeat"
    return None
