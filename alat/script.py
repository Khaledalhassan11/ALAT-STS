"""The end of a call: the assistant's sign-off, and when it may be said.

The sign-off hangs up, so it is not left to the model alone. It is dropped
from a reply that asks something, and from one that has just answered a
visitor who gave no sign of leaving.
"""

from __future__ import annotations

import re

from alat import config


def normalise(text: str) -> str:
    """Fold the spelling variations Arabic text moves between, and punctuation."""
    text = (text or "").strip().casefold()
    text = re.sub(r"[\u064b-\u0652\u0640]", "", text)  # diacritics, tatweel
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Sign-offs a paraphrasing model reaches for. Only at the end of a line: "say
# goodbye to long commutes" is a sentence, not a farewell.
_SIGN_OFF = re.compile(r"(?:^|\s)(?:في امان الله|مع السلامه|goodbye|good bye|bye bye|bye)$")


def is_farewell(text: str) -> bool:
    """True when the assistant's line signs the call off."""
    folded = normalise(text)
    if not folded:
        return False
    if any(normalise(line) in folded for line in config.FAREWELL.values()):
        return True
    return bool(_SIGN_OFF.search(folded))


def asks_question(text: str) -> bool:
    return "؟" in (text or "") or "?" in (text or "")


# The model sometimes leaves out the space after a full stop.
_SENTENCE = re.compile(r"(?<=[.!?؟])(?:\s+|(?=[\u0621-\u064a]))")
_CLAUSE = re.compile(r"(?<=[،,])\s+")


def _pieces(text: str) -> list[list[str]]:
    """Its sentences, each as its clauses."""
    return [_CLAUSE.split(sentence) for sentence in _SENTENCE.split(text) if sentence.strip()]


def without_farewell(text: str) -> str:
    """`text` without its sign-off, keeping whatever was said before it, even
    in the same sentence. Empty when it was nothing else."""
    scripted = {
        normalise(clause)
        for line in config.FAREWELL.values()
        for sentence in _pieces(line)
        for clause in sentence
    }
    kept = []
    for clauses in _pieces(text):
        whole = len(clauses)
        while clauses and (normalise(clauses[-1]) in scripted or is_farewell(clauses[-1])):
            clauses.pop()
        if clauses:
            sentence = " ".join(clauses)
            kept.append(sentence if len(clauses) == whole else sentence.rstrip(" ،,") + ".")
    return " ".join(kept).strip()


# "You're welcome" may come before a goodbye; an answer may not.
_PLEASANTRY_WORDS = 3


def is_only_farewell(reply: str) -> bool:
    """A reply that is nothing but a goodbye was meant as one."""
    return is_farewell(reply) and len(normalise(without_farewell(reply)).split()) <= _PLEASANTRY_WORDS


# How a visitor lets go of a conversation. The first list ends it wherever it
# appears; the second only in a turn that says little else, since "thanks, and
# who is the CEO?" is not a goodbye.
_LEAVING = re.compile(
    r"\b(?:good ?bye|bye|see you|that s all|that is all|that ll be all|nothing else)\b"
    r"|مع السلامه|في امان الله|وداعا|الي اللقاء|(?:^|\s)باي(?:\s|$)|هذا كل شي|بس كذا|ما عندي (?:شي|سوال)"
)
_CLOSING = re.compile(
    r"\b(?:thanks|thank you|thank|cheers|no|nope|done|great|perfect|ok|okay)\b"
    r"|شكرا|مشكور|يعطيك العافيه|تسلم|ما قصرت|خلاص|(?:^|\s)لا(?:\s|$)|تمام"
)
_CLOSING_WORDS = 6


def visitor_is_leaving(utterance: str) -> bool:
    if asks_question(utterance):
        return False
    folded = normalise(utterance)
    return bool(_LEAVING.search(folded)) or (
        len(folded.split()) <= _CLOSING_WORDS and bool(_CLOSING.search(folded))
    )


# ── Detail ───────────────────────────────────────────────────────────────
# Left to itself the model answers everything at the length of its facts. The
# visitor's own words decide instead: short, unless they ask for more or for
# the whole of a list. Matched against `normalise`d text.

_DETAIL = re.compile(
    r"\b(?:details?|detailed|explain|elaborate|step by step|walk me through|in depth|how exactly|exactly how"
    r"|(?:tell|say|know|hear|learn) (?:me |us )?(?:a (?:bit|little) )?more|more (?:about|info|information|on)"
    r"|everything (?:about|on|you)|all about|full (?:story|background|picture|list)"
    r"|all of (?:them|it)|(?:name|list) (?:them|all|every)|the (?:rest|others))\b"
    r"|^(?:and |some |any )?more(?: please)?$|^(?:go on|continue)$"
    r"|تفاصيل|تفصيل|\b(?:و?اشرح|شرح|و?وضح|و?فصل|زيدني|زودني|خطوه|كلهم|كلها|جميعهم|الباقي|باقي|سيرته|نبذه)"
    r"|\bكل شي|اكثر عن|(?:كلمني|قول لي|علمني|خبرني|احك لي) اكثر|^و?(?:اكثر|كمل|كملي)$"
)


# The rest of a list the visitor has been given the start of.
_ALL = re.compile(
    r"\ball of (?:them|it)\b|\b(?:name|list) (?:them all|all|every)\b|\bfull list\b|\b(?:the (?:rest|others))\b"
    r"|\b(?:كلهم|كلها|جميعهم|الباقي|باقي)"
)
# What a reply says when it puts a page up, or sends the visitor to one.
_PAGE = re.compile(
    r"\b(?:page|screen|form|website|online|portal|register|apply)\b|صفحه|الشاشه|شاشتك|نموذج|موقعنا|الموقع|بوابه|رابط"
)


# The sentence that hands over to a page. Narrower than the above: "the website
# has not confirmed it" is a fact like any other.
_OFFER = re.compile(r"\b(?:page|screen)\b|صفحه|الشاشه|شاشتك")


def offers_page(sentence: str) -> bool:
    """Whether this sentence sends the visitor to a page on the screen."""
    return bool(_OFFER.search(normalise(sentence)))


def asks_for_all(utterance: str) -> bool:
    """Whether the visitor asked for the whole of a list."""
    return bool(_ALL.search(normalise(utterance)))


def mentions_page(reply: str) -> bool:
    """Whether these words tell the visitor about a page or a form."""
    return bool(_PAGE.search(normalise(reply)))


def asks_for_detail(utterance: str) -> bool:
    """Whether the visitor asked for a full answer rather than a quick one."""
    return bool(_DETAIL.search(normalise(utterance)))
