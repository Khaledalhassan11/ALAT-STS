"""What the assistant knows: the facts file and the pages it can show.

The whole facts file goes into the system prompt. It is small enough for that
(about eight thousand tokens), and it beats a per-turn lookup on both counts
that matter in a spoken conversation: nothing is missed because a transcript
misspelt a name, and there is no extra round trip before the first word.
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

from alat import config


@lru_cache(maxsize=1)
def facts() -> str:
    """The facts, from the first `##` heading on."""
    text = config.KNOWLEDGE_FILE.read_text(encoding="utf-8")
    start = re.search(r"^## ", text, re.MULTILINE)
    if not start:
        raise RuntimeError(f"{config.KNOWLEDGE_FILE} has no `##` sections")
    return text[start.start():].strip()


@lru_cache(maxsize=1)
def links() -> dict[str, dict[str, Any]]:
    """Page id -> its titles, addresses and when to show it."""
    return json.loads(config.LINKS_FILE.read_text(encoding="utf-8"))


def link_guide() -> str:
    """The pages, as the model is told about them. No addresses: it cannot read
    one aloud that it was never given."""
    return "\n".join(f"- {key}: {entry['when']}" for key, entry in links().items())


def card(key: str, language: str) -> dict[str, str] | None:
    """What the page needs to draw one link, or None for an id we do not have."""
    entry = links().get(key)
    if entry is None:
        return None
    return {
        "id": key,
        "title": entry["title"][language],
        "detail": entry["detail"][language],
        "url": entry["url"][language],
    }


# ── names the recogniser misheard ────────────────────────────────────────
# A transcript turns "عبدالعزيز الزمام" into "عبدالعزيز الزمان" and "Hoppe" into
# "Hopper", and the model then answers that it knows no such person. So the
# names are compared here by sound, and it is told whom they come close to.

_ARABIC_SAME = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ص": "س", "ط": "ت", "ظ": "ض", "ذ": "ز"})


def _sound(name: str) -> str:
    """`name` as one run of letters, with those that sound alike made one."""
    text = re.sub(r"[\u064b-\u0652]", "", name.casefold()).translate(_ARABIC_SAME)
    text = re.sub(r"\b(al|el)[\s-]*(?=[a-z])", "", text)
    text = re.sub(r"\bال(?=[\u0621-\u064a]{3})", "", text)
    text = re.sub(r"[^a-z\u0621-\u064a]", "", text)
    for heard, same in (("ph", "f"), ("ck", "k"), ("c", "k"), ("q", "k"), ("ee", "i"), ("y", "i"), ("oo", "u"), ("z", "s")):
        text = text.replace(heard, same)
    return re.sub(r"(.)\1+", r"\1", text)


@lru_cache(maxsize=1)
def _people() -> list[tuple[dict[str, str], str, str]]:
    people = json.loads((config.KNOWLEDGE_FILE.parent / "people.json").read_text(encoding="utf-8"))
    return [(person, _sound(person[lang]), lang) for person in people for lang in ("en", "ar")]


# "اسمي خالد الفلاح" is the visitor, not Khalid Al-Falih. The name after such
# words, up to three words of it, is left out.
_INTRODUCES_SELF = re.compile(
    r"(?:\b(?:my name is|my name's|i'm|i’m|i am|this is|call me)|(?<!\w)(?:و?اسمي|أنا|انا|معك|معاك))(?:\s+[^\W\d_][\w'-]*){1,3}",
    re.IGNORECASE,
)


def _without_article(word: str) -> str:
    return re.sub(r"^(?:ال|al-?|el-?)", "", word.casefold())


def misheard_people(text: str) -> list[dict[str, str]]:
    """The people whose names `text` comes close to without naming them, closest first."""
    text = _INTRODUCES_SELF.sub(" ", text)
    words = re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", text)
    windows = {_sound(" ".join(words[i : i + n])) for n in (2, 3, 4) for i in range(len(words) - n + 1)}
    alone = {_sound(word): word for word in words}
    whole = _sound(text)
    close: dict[str, tuple[float, dict[str, str]]] = {}
    for person, name, lang in _people():
        if name in whole and person[lang].casefold() in text.casefold():
            return []
        surname = person[lang].split()[-1]
        heard = alone.get(_sound(surname), surname)
        # "سلمان" is a name of its own, not a misheard "السلمان".
        if len(_sound(surname)) >= 5 and _without_article(heard) != _without_article(surname):
            close[person["en"]] = (1.0, person)
        for window in windows:
            if window[:1] != name[:1] or abs(len(window) - len(name)) > 3:
                continue
            likeness = SequenceMatcher(None, window, name).ratio()
            if likeness >= 0.78 and likeness > close.get(person["en"], (0.0,))[0]:
                close[person["en"]] = (likeness, person)
    ranked = sorted(close.values(), key=lambda found: -found[0])
    return [person for likeness, person in ranked[:2] if likeness > ranked[0][0] - 0.06]
