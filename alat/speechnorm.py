"""Turn written Arabic or English into text a synthesiser reads correctly.

The model writes digits, currency signs and acronyms, and the synthesiser
guesses at all three. None of that is fixable by prompting; the reliable
place is between the text and the voice, where the rules are deterministic.

Applied to everything sent for synthesis, so the on-screen transcript keeps
the readable figures while the audio gets spoken words. A line containing any
Arabic goes through the Arabic rules, which leave company names written in
Latin letters alone; anything else goes through the English ones.
"""

from __future__ import annotations

import re

# ── Arabic cardinals, in their spoken forms ("ألفين وثلاثين", not "ألفان وثلاثون") ─────────────────────────────────────────────────────

_ONES = ["", "واحد", "اثنين", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"]
_TEENS = [
    "عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر",
    "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر",
]
_TENS = ["", "", "عشرين", "ثلاثين", "أربعين", "خمسين", "ستين", "سبعين", "ثمانين", "تسعين"]
_HUNDREDS = [
    "", "مئة", "مئتين", "ثلاثمئة", "أربعمئة",
    "خمسمئة", "ستمئة", "سبعمئة", "ثمانمئة", "تسعمئة",
]

_LETTERS = {
    "a": "إيه", "b": "بي", "c": "سي", "d": "دي", "e": "إي", "f": "إف",
    "g": "جي", "h": "إتش", "i": "آي", "j": "جيه", "k": "كيه", "l": "إل",
    "m": "إم", "n": "إن", "o": "أو", "p": "بي", "q": "كيو", "r": "آر",
    "s": "إس", "t": "تي", "u": "يو", "v": "في", "w": "دبليو", "x": "إكس",
    "y": "واي", "z": "زد",
}

# Words for the parts of a web address, so a domain reads as speech.
_DOMAIN_WORDS = {
    "alat": "آلات", "gov": "جوف", "sa": "إس إيه", "com": "كوم",
    "org": "أورغ", "net": "نت", "www": "دبليو دبليو دبليو", "edu": "إي دي يو",
}

# Acronyms with a settled Arabic pronunciation; any other is spelt out.
_ACRONYMS = {
    "SAR": "ريال", "ISO": "آيزو", "LEAP": "ليب", "KAUST": "كاوست", "KACST": "كاكست",
    "SILZ": "سيلز", "MENA": "مينا", "SABIC": "سابك", "HUMAIN": "هيوماين", "NEOM": "نيوم",
    "SAP": "ساب", "ALAT": "آلات", "INSEAD": "إنسياد", "ROSHN": "روشن", "SITE": "سايت", "SAMA": "ساما",
    "YANPET": "ينبت", "KEMYA": "كيميا", "MODON": "مدن", "ZODCON": "زودكون", "KFUPM": "جامعة الملك فهد",
}

_MONTHS = [
    "", "يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
    "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر",
]

# Numbers under seven digits to read digit by digit rather than as a
# quantity; anything longer already is (see _PHONE). None at present.
_SHORT_CODES: frozenset[str] = frozenset()

_ARABIC_INDIC_DIGITS = {ord("٠") + i: ord("0") + i for i in range(10)}
_ARABIC_INDIC_DIGITS.update({ord("۰") + i: ord("0") + i for i in range(10)})


def _under_hundred(n: int) -> str:
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n - 10]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _TENS[tens]
    # Arabic says the unit first: "خمسة وعشرون".
    return f"{_ONES[ones]} و{_TENS[tens]}"


def _under_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if rest:
        parts.append(_under_hundred(rest))
    return " و".join(parts)


def _scale(n: int, one: str, two: str, few: str, many: str) -> str:
    """Arabic pluralises by count: 1, 2, 3-10, then 11+."""
    if n == 1:
        return one
    if n == 2:
        return two
    if 3 <= n <= 10:
        return f"{_under_thousand(n)} {few}"
    return f"{_under_thousand(n)} {many}"


def number_to_words(n: int) -> str:
    if n == 0:
        return "صفر"
    if n < 0:
        return f"سالب {number_to_words(-n)}"

    parts: list[str] = []
    for divisor, forms in (
        (1_000_000_000, ("مليار", "مليارين", "مليارات", "مليار")),
        (1_000_000, ("مليون", "مليونين", "ملايين", "مليون")),
        (1_000, ("ألف", "ألفين", "آلاف", "ألف")),
    ):
        count, n = divmod(n, divisor)
        if count:
            parts.append(_scale(count, *forms))
    if n:
        parts.append(_under_thousand(n))
    return " و".join(parts)


def _digits_one_by_one(text: str) -> str:
    return " ".join(_ONES[int(d)] if d != "0" else "صفر" for d in text if d.isdigit())


# ── Patterns ─────────────────────────────────────────────────────────────

_DOMAIN = re.compile(r"\b((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})\b")
_EMAILISH = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+")
# Day, month, year. The model writes the separator as a slash or as one of the
# hyphens ("4-11-2026", or with the non-breaking ‑ it likes in Arabic).
_DATE = re.compile(r"(?<!\d)(\d{1,2})\s*[/\-‐‑–]\s*(\d{1,2})\s*[/\-‐‑–]\s*(\d{4})(?!\d)")
# Digit runs are bounded by "not another digit" rather than \b: Arabic glues
# its one-letter prefixes onto numbers ("و57 هللة", "بـ599 ريال"), and a
# letter next to a digit is not a word boundary, so \b would skip them.
_PHONE = re.compile(r"\+\d[\d\s-]{6,}\d|(?<!\d)\d{7,}(?!\d)")
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[.,٬]\d{3})+(?![\d])")
_PERCENT = re.compile(r"(\d+(?:[.٫]\d+)?)\s*[%٪]")
_DECIMAL = re.compile(r"(?<!\d)(\d+)[.٫](\d+)(?!\d)")
_INTEGER = re.compile(r"(?<!\d)\d+(?!\d)")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
# "375 الف" is 375 *thousand*; "40000 ألف" is 40,000 written loosely, where
# the word is redundant. The number's own size tells them apart.
_SCALED_THOUSAND = re.compile(r"(?<!\d)(\d+)\s*(?:ألف|الف|آلاف|الاف)(?![\w])")
# The riyal in its written abbreviations, expanded before any number rule
# runs so "1,250.14 ر.س" is read as an amount rather than a decimal.
# Not inside a word: "مارس" (March) ends in the same two letters.
_RIYAL_ABBREV = re.compile(r"(?<!\w)ر\s?[.٫]?\s?س(?![\w])|\bSAR\b|ريالاً|ريالا(?![\w])")
# An amount with a fractional part in riyals is riyals and halalas, which is
# how a person reads "1252.14 ريال" aloud.
_MONEY = re.compile(r"(?<!\d)(\d+)[.٫](\d{1,2})\s*ريال")


def _spell_label(label: str) -> str:
    lowered = label.lower()
    if lowered in _DOMAIN_WORDS:
        return _DOMAIN_WORDS[lowered]
    if lowered.isdigit():
        return number_to_words(int(lowered))
    return " ".join(_LETTERS.get(ch, ch) for ch in lowered if ch.isalnum())


def _say_domain(match: re.Match) -> str:
    labels = match.group(1).split(".")
    return " دوت ".join(_spell_label(part) for part in labels)


def _say_money(match: re.Match) -> str:
    riyals = int(match.group(1))
    halalas = int(match.group(2).ljust(2, "0"))
    if halalas == 0:
        return f"{number_to_words(riyals)} ريال"
    return f"{number_to_words(riyals)} ريال و{number_to_words(halalas)} هللة"


# A currency sign or code ahead of its amount, which Arabic says after it.
_CURRENCY_FIRST = re.compile(r"(US\$|\$|€|USD|EUR)\s?(\d[\d.,]*)(\s*(?:مليارات|مليار|ملايين|مليون|ألف|آلاف))?")
_CURRENCY_AR = {"US$": "دولار", "$": "دولار", "USD": "دولار", "€": "يورو", "EUR": "يورو"}
_DUAL = {"مليار": "مليارين", "مليون": "مليونين", "ألف": "ألفين"}
_ARABIC_LETTER = re.compile(r"[\u0621-\u064a]")


# An account name: "alat_tech". The sign is said, or the visitor hears one word.
_HANDLE = re.compile(r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])")


def normalize(text: str) -> str:
    """Rewrite `text` so a synthesiser pronounces it correctly."""
    if not text:
        return text
    if _ARABIC_LETTER.search(text):
        return _normalize_arabic(_HANDLE.sub(" شرطة سفلية ", text))
    return _normalize_english(_HANDLE.sub(" underscore ", text))


def _normalize_arabic(text: str) -> str:

    # Arabic-Indic digits reach us from the model ("٩٠ يومًا"). Fold them to
    # ASCII so every rule below sees one representation.
    text = text.translate(_ARABIC_INDIC_DIGITS)

    text = _CURRENCY_FIRST.sub(
        lambda m: f"{m.group(2)}{m.group(3) or ''} {_CURRENCY_AR[m.group(1)]}", text
    )
    text = _RIYAL_ABBREV.sub("ريال", text)

    text = _EMAILISH.sub(lambda m: _say_domain_email(m.group(0)), text)
    text = _DOMAIN.sub(_say_domain, text)

    text = _DATE.sub(_say_date, text)

    # A number written with thousands separators is one quantity, not a decimal.
    text = _THOUSANDS.sub(lambda m: str(int(re.sub(r"[.,٬]", "", m.group(0)))), text)

    text = _MONEY.sub(_say_money, text)

    text = _PERCENT.sub(lambda m: f"{_say_number_token(m.group(1))} بالمئة", text)

    # Long runs of digits are account, meter and phone numbers: read out, not counted.
    text = _PHONE.sub(lambda m: _digits_one_by_one(m.group(0)), text)

    # Two of something is its own word in Arabic: "مليارين", not "اثنين مليار".
    text = re.sub(r"(?<![\d.,])2\s+(مليار|مليون|ألف)(?!\w)", lambda m: _DUAL[m.group(1)], text)
    text = _SCALED_THOUSAND.sub(_say_thousands, text)
    text = _DECIMAL.sub(
        lambda m: f"{number_to_words(int(m.group(1)))} فاصلة {_digits_one_by_one(m.group(2))}",
        text,
    )
    text = _INTEGER.sub(lambda m: _say_number_token(m.group(0)), text)

    # Only acronyms: a name such as "TK Elevator" keeps its word, which the
    # synthesiser says properly in the middle of an Arabic sentence.
    text = _ACRONYM.sub(lambda m: _ACRONYMS.get(m.group(0), _spell_label(m.group(0))), text)

    # A "+" whose digits have just been spelled out is left dangling.
    text = re.sub(r"(?<!\d)\+(?!\d)", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _say_thousands(match: re.Match) -> str:
    value = int(match.group(1))
    return number_to_words(value * 1000 if value < 1000 else value)


def _say_date(match: re.Match) -> str:
    day, month, year = (int(g) for g in match.groups())
    month_name = _MONTHS[month] if 1 <= month <= 12 else number_to_words(month)
    return f"{number_to_words(day)} من {month_name} سنة {number_to_words(year)}"


def _say_number_token(token: str) -> str:
    if token in _SHORT_CODES:
        return _digits_one_by_one(token)
    try:
        return number_to_words(int(token))
    except ValueError:
        return token


def _say_domain_email(raw: str) -> str:
    local, _, domain = raw.partition("@")
    said_domain = " دوت ".join(_spell_label(p) for p in domain.split("."))
    return f"{_spell_label(local)} آت {said_domain}"


# ── English ──────────────────────────────────────────────────────────────

_EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_EN_MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
_EN_IRREGULAR = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}
# Acronyms people say as words. Any other run of capitals is read letter by letter.
_EN_WORDS = {
    "LEAP": "Leap", "MENA": "Meena", "KAUST": "Kowst", "KACST": "Kakst", "SILZ": "Silz",
    "SABIC": "Sabic", "HUMAIN": "Humane", "NEOM": "Neom", "ALAT": "Alat", "HVAC": "H-vac", "SAP": "S A P",
    "INSEAD": "Insead", "ROSHN": "Roshn", "SITE": "Site", "SAMA": "Sama", "YANPET": "Yanpet", "KEMYA": "Kemya",
    "MODON": "Modon", "ZODCON": "Zodcon", "SEED": "Seed",
}
_EN_CURRENCY = {
    "US$": "US dollars", "$": "dollars", "USD": "US dollars", "€": "euros", "EUR": "euros", "SAR": "Saudi riyals",
}
_EN_MONEY = re.compile(
    r"(US\$|\$|€|\b(?:USD|EUR|SAR))\s?(\d[\d,]*(?:\.\d+)?)(\s?(?:thousand|million|billion|trillion))?", re.IGNORECASE
)
_EN_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?!\w)")
# The number of a standard is a quantity, unlike other codes of five digits.
_EN_ISO = re.compile(r"\bISO (\d{4,5})\b")
_EN_ORDINAL = re.compile(r"\b(\d{1,3})(?:st|nd|rd|th)\b", re.IGNORECASE)


def _en_words(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _EN_TENS[tens] + (f"-{_EN_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_EN_ONES[hundreds]} hundred" + (f" and {_en_words(rest)}" if rest else "")
    for size, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            count, rest = divmod(n, size)
            joiner = " and " if 0 < rest < 100 else " "
            return f"{_en_words(count)} {name}" + (f"{joiner}{_en_words(rest)}" if rest else "")
    raise AssertionError("unreachable")


def _en_ordinal(n: int) -> str:
    head, sep, last = _en_words(n).rpartition("-")
    if not sep:
        head, sep, last = _en_words(n).rpartition(" ")
    if last in _EN_IRREGULAR:
        last = _EN_IRREGULAR[last]
    elif last.endswith("y"):
        last = f"{last[:-1]}ieth"
    else:
        last = f"{last}th"
    return f"{head}{sep}{last}"


def _en_number(match: re.Match) -> str:
    whole, fraction = match.group(1), match.group(2)
    n = int(whole.replace(",", ""))
    if fraction:
        return f"{_en_words(n)} point {' '.join(_EN_ONES[int(d)] for d in fraction)}"
    if "," not in whole:
        if len(whole) == 4 and 1900 <= n <= 2099:
            century, rest = divmod(n, 100)
            if 2000 <= n <= 2009:
                return _en_words(n)
            return f"{_en_words(century)} {_en_words(rest) if rest >= 10 else ('oh ' + _EN_ONES[rest] if rest else 'hundred')}"
        # Registration numbers and postcodes are read out, not counted.
        if len(whole) > 6 or (len(whole) == 5 and n % 100) or (len(whole) > 1 and whole[0] == "0"):
            return " ".join(_EN_ONES[int(d)] for d in whole)
    return _en_words(n)


def _en_money(match: re.Match) -> str:
    unit = _EN_CURRENCY[match.group(1).upper()]
    # "a 160 million euro joint venture", but "160 million euros".
    if re.match(r"\s(?:joint|venture|investment|deal|partnership|plan|project|factory|contribution)", match.string[match.end():]):
        unit = unit.removesuffix("s")
    return f"{match.group(2)}{match.group(3) or ''} {unit}"


def _normalize_english(text: str) -> str:
    text = _EN_MONEY.sub(_en_money, text)
    text = re.sub(rf"\b(\d{{1,2}})\s+{_EN_MONTH}\b", lambda m: f"{m.group(2)} {_en_ordinal(int(m.group(1)))}", text)
    text = re.sub(rf"\b{_EN_MONTH}\s+(\d{{1,2}})\b(?!,?\d)", lambda m: f"{m.group(1)} {_en_ordinal(int(m.group(2)))}", text)
    text = _EN_ORDINAL.sub(lambda m: _en_ordinal(int(m.group(1))), text)
    text = re.sub(r"(?<=\d)\s?[%٪]", " percent", text)
    text = _EN_ISO.sub(lambda m: f"ISO {_en_words(int(m.group(1)))}", text)
    text = _EN_NUMBER.sub(_en_number, text)
    text = text.replace("&", " and ")
    text = re.sub(
        r"\b[A-Z]{2,6}\b", lambda m: _EN_WORDS.get(m.group(0), " ".join(m.group(0))), text
    )
    return re.sub(r"\s{2,}", " ", text).strip()
