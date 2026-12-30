"""The text between the model and the voice: tags, chunks, goodbyes, repeats,
numbers, and the facts and pages everything rests on."""

from __future__ import annotations

import pytest

from alat import agent, config, knowledge, repair, script
from alat.speechnorm import normalize


async def _stream(*pieces: str):
    for piece in pieces:
        yield {"text": piece}


# ── knowledge ────────────────────────────────────────────────────────────


def test_every_page_has_both_languages_and_an_https_address():
    assert knowledge.links()
    for key, entry in knowledge.links().items():
        for language in config.LANGUAGES:
            card = knowledge.card(key, language)
            assert card["title"] and card["detail"], key
            assert card["url"].startswith(("https://alat.com/", "https://forms.alat.com/")), key
    assert knowledge.card("nothing", "en") is None


def test_the_prompt_carries_the_facts_but_no_address_or_file_notes():
    prompt = agent.build_system_prompt(voice="rakan", language="en")
    assert "Muhammad Nasser Aldawood" in prompt
    assert "http" not in prompt and "How to edit it" not in prompt
    assert "Rakan" in prompt and "masculine" in prompt
    assert all(f"- {key}:" in prompt for key in knowledge.links())


# ── page tags ────────────────────────────────────────────────────────────


async def _split(*pieces: str) -> tuple[str, list[str]]:
    events = [event async for event in agent.split_tags(_stream(*pieces))]
    return "".join(e.get("text", "") for e in events), [e["show"] for e in events if "show" in e]


async def test_a_tag_is_taken_out_however_it_is_cut():
    assert await _split("Apply online. [[careers]]") == ("Apply online. ", ["careers"])
    assert await _split("Apply online. [", "[car", "eers]", "]") == ("Apply online. ", ["careers"])
    assert await _split("[[report]]") == ("", ["report"])


async def test_brackets_that_are_not_a_tag_are_kept_and_half_a_tag_is_not_spoken():
    assert await _split("a [note] here") == ("a [note] here", [])
    assert await _split("Apply online. [[care") == ("Apply online. ", [])


# ── chunks ───────────────────────────────────────────────────────────────


async def _chunks(*pieces: str) -> list[str]:
    return [e["text"] async for e in agent.speakable_chunks(_stream(*pieces)) if "text" in e]


async def test_chunks_break_at_sentences_not_inside_numbers_or_titles():
    text = "The Acting Chief Executive Officer is Dr. Muhammad Aldawood. Alat targets 39,000 jobs and $9.3 billion of GDP by the year 2030, and more. "
    chunks = await _chunks(*[c for c in text])
    assert chunks[0] == "The Acting Chief Executive Officer is Dr. Muhammad Aldawood."
    assert " ".join(chunks) == text.strip()


def test_sentences_are_told_from_titles_and_decimals():
    assert agent.sentences("It is led by Dr. Karsten Hoppe. GDP is 9.3 billion. Good") == [
        "It is led by Dr. Karsten Hoppe.", "GDP is 9.3 billion.", "Good",
    ]
    assert agent.sentences("يديره د. كارستن هوبو. تمام؟ نعم") == ["يديره د. كارستن هوبو.", "تمام؟", "نعم"]


def test_typography_is_flattened_for_the_voice():
    assert agent.clean_for_speech("world‑class **AI** — “now”") == "world-class AI, now"
    assert agent.clean_for_speech("بنهاية ٢٠٢٧.شكراً") == "بنهاية ٢٠٢٧. شكراً"
    assert agent.clean_for_speech("by 2030.Thank you, alat.com") == "by 2030. Thank you, alat.com"
    assert agent.clean_for_speech("مصنع 200\u202f000 متر") == "مصنع 200,000 متر"


def test_a_misspelt_saudis_is_put_right():
    assert agent.clean_for_speech("مسار حديثي التخرج للسوّاديين فقط.") == "مسار حديثي التخرج للسعوديين فقط."
    assert agent.clean_for_speech("للسعوديين والسودانيين") == "للسعوديين والسودانيين"


def test_letters_of_other_alphabets_become_arabic_ones():
    assert agent.clean_for_speech("باسبورٹ کابیتال") == "باسبورت كابيتال"


def test_an_account_name_keeps_its_underscore_and_is_said_with_it():
    assert agent.clean_for_speech("_Follow_ X at **alat_tech**.") == "Follow X at alat_tech."
    assert normalize("X at alat_tech") == "X at alat underscore tech"
    assert "شرطة سفلية" in normalize("حسابنا في إكس alat_tech")


# ── goodbyes ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("language", config.LANGUAGES)
def test_the_scripted_farewell_is_recognised_and_removable(language):
    line = config.FAREWELL[language]
    assert script.is_farewell(line)
    assert script.without_farewell(line) == ""
    answer = {"en": "You can apply online.", "ar": "تقدر تقدم من موقعنا."}[language]
    assert script.without_farewell(f"{answer} {line}") == answer


@pytest.mark.parametrize(
    ("reply", "kept"),
    [
        # Seen live: no space after the full stop, and the call was hung up on.
        ("المصنع متوقع يكتمل بنهاية ٢٠٢٧.شكراً لتواصلك مع آلات، في أمان الله.", "المصنع متوقع يكتمل بنهاية ٢٠٢٧."),
        ("المصنع متوقع يكتمل بنهاية 2027، في أمان الله.", "المصنع متوقع يكتمل بنهاية 2027."),
        ("The plant is due by the end of 2027, goodbye.", "The plant is due by the end of 2027."),
        ("You can apply on alat.com, in English or Arabic.", "You can apply on alat.com, in English or Arabic."),
    ],
)
def test_an_answer_survives_the_goodbye_attached_to_it(reply, kept):
    assert script.without_farewell(reply) == kept
    assert not script.is_only_farewell(reply)


def test_a_goodbye_may_open_with_a_courtesy():
    assert script.is_only_farewell("You're welcome. " + config.FAREWELL["en"])
    assert script.is_only_farewell("العفو. " + config.FAREWELL["ar"])
    assert not script.is_only_farewell("You're welcome.")


@pytest.mark.parametrize("text", ["Thanks, that's all. Bye.", "No, thank you", "لا شكراً", "مشكور ما قصرت، مع السلامة"])
def test_a_visitor_who_is_leaving(text):
    assert script.visitor_is_leaving(text)


@pytest.mark.parametrize("text", ["Thanks, and who is the CEO?", "How do I apply for a job", "لا، أبغى أعرف عن القطاعات عندكم بالتفصيل"])
def test_a_visitor_who_is_not(text):
    assert not script.visitor_is_leaving(text)


# ── "say that again" ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Say that again please", "repeat"), ("Sorry?", "repeat"), ("I didn’t catch that", "repeat"),
        ("ما سمعت", "repeat"), ("عيد لو سمحت", "repeat"), ("وش قلت؟", "repeat"),
        ("I don't understand", "clarify"), ("ما فهمت", "clarify"),
        ("I didn't understand the Lenovo deal", None), ("ما فهمت موضوع القطاعات", None),
        ("كل عام وأنتم بخير بمناسبة عيد الفطر", None), ("What does Alat do?", None), ("", None),
    ],
)
def test_repair(text, kind):
    assert repair.classify(text) == kind


# ── language ─────────────────────────────────────────────────────────────


def test_language_follows_the_visitors_words():
    assert agent.language_of("وش علاقتكم مع Lenovo", "en") == "ar"
    assert agent.language_of("What is آلات", "ar") == "en"
    assert agent.language_of("2030?", "en") == "en"


# ── numbers and names, spoken ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("US$100 billion by 2030", "one hundred billion U S dollars by twenty thirty"),
        ("a €160 million joint venture", "a one hundred and sixty million euro joint venture"),
        ("39,000 jobs, 15%", "thirty-nine thousand jobs, fifteen percent"),
        ("31 August 2026", "August thirty-first twenty twenty-six"),
        ("$9.3 billion", "nine point three billion dollars"),
        ("Riyadh 12329", "Riyadh one two three two nine"),
        ("Alat's PIF-backed HVAC", "Alat's P I F-backed H-vac"),
        ("100 مليار دولار بحلول 2030", "مئة مليار دولار بحلول ألفين وثلاثين"),
        ("US$2 مليار في لينوفو", "مليارين دولار في لينوفو"),
        ("مارس 2025", "مارس ألفين وخمسة وعشرين"),
        ("مشروع TK Elevator", "مشروع تي كيه Elevator"),
        ("آلات تملك 15٪ من الشركة", "آلات تملك خمسة عشر بالمئة من الشركة"),
        ("شهادة من INSEAD، وعمل في ROSHN", "شهادة من إنسياد، وعمل في روشن"),
        ("ISO 37005, and an MBA from INSEAD", "I S O thirty-seven thousand and five, and an M B A from Insead"),
    ],
)
def test_normalised(written, spoken):
    assert normalize(written) == spoken


# ── detail ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("asked", [
    "Tell me in detail about Lenovo.", "More details please.", "Explain the elevator factory", "Can you tell me a bit more?",
    "Name all of them please.", "More please", "How exactly do I apply?", "Who are the others?", "What's his full background?",
    "عطني تفاصيل مشروع لينوفو", "تفاصيل أكثر", "اشرح لي القطاع", "وضّح لي", "كلمني أكثر عن المصنع", "مين الباقي؟", "أكثر", "قول لي كل شيء عنهم",
])
def test_a_request_for_detail_is_recognised(asked):
    assert script.asks_for_detail(asked)


@pytest.mark.parametrize("asked", [
    "What is your deal with Lenovo?", "Who is the CEO?", "What else does he run?", "How many more than 39,000 jobs?", "Tell me about Alat",
    "Do you make more than one product?", "وش مشروعكم مع لينوفو؟", "وكم مساحته؟", "أكثر من كم وظيفة؟", "كلمني عن القطاعات", "الثاني",
])
def test_a_plain_question_is_not_taken_for_one(asked):
    assert not script.asks_for_detail(asked)


def test_the_whole_of_a_list_is_told_from_more_about_it():
    assert all(script.asks_for_all(t) for t in ("Name all of them please.", "Who are the others?", "مين الباقي؟", "عطني أسماءهم كلهم"))
    assert not any(script.asks_for_all(t) for t in ("More details please.", "Who is on your board?", "تفاصيل أكثر"))


def test_a_list_the_model_wrote_anyway_is_read_as_sentences():
    listed = "1. Dr. Muhammad Aldawood, acting CEO\n2. Abdulaziz Alfakhri, CFO\n\nAnd more:\n- Ray Wah"
    assert agent.clean_for_speech(listed) == "Dr. Muhammad Aldawood, acting CEO. Abdulaziz Alfakhri, CFO. And more: Ray Wah"


def test_the_company_has_one_name_in_each_language():
    assert agent.clean_for_speech("آلات announced a joint venture.") == "Alat announced a joint venture."
    assert agent.clean_for_speech("آلات أعلنت شراكة مع Lenovo.") == "آلات أعلنت شراكة مع Lenovo."
    # The goodbye is recognised word for word, wherever it turns up.
    assert config.FAREWELL["ar"] in agent.clean_for_speech(f"The program has finished, as announced. {config.FAREWELL['ar']}")


def test_every_page_the_facts_name_exists():
    import re

    named = re.findall(r"Page: (\w+)", knowledge.facts())
    assert len(named) > 10 and set(named) <= set(knowledge.links())


# ── the same answer twice ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("said", "sentence", "again"),
    [
        (
            "Alat targets 100 billion US dollars of investment by 2030, about 375 billion Saudi riyals.",
            "Alat's goal is 100 billion US dollars of investment by 2030, which equals 375 billion Saudi riyals.",
            True,
        ),
        ("The robots will be based on SoftBank's own technology.", "The robots will be based on SoftBank's own technology.", True),
        ("The President of the AI & Digital Hardware sector is Ray Wah.", "The President of the Home & Medical Equipment sector is Dr. Stefan Hoetzl.", False),
        ("Lenovo aims for 15,000 direct jobs in Saudi Arabia by 2030.", "Lenovo aims for 45,000 indirect jobs in Saudi Arabia by 2030.", False),
        ("المقر الإقليمي افتتح في الرياض في برج المجدول", "المصنع في الرياض المتكاملة على مساحة 200,000 متر مربع", False),
    ],
)
def test_an_answer_given_twice_is_told_from_a_list(said, sentence, again):
    assert agent.says_again(sentence, [said]) is again


def test_sentences_run_together_are_separated():
    assert agent.clean_for_speech("375 billion riyals).Alat's goal") == "375 billion riyals). Alat's goal"


# ── figures survive the clean-up ─────────────────────────────────────────


@pytest.mark.parametrize(
    "piece",
    ["9.3 billion US dollars", "58.7 gigawatts", "9.3 مليار دولار", "10.42 Hong Kong dollars", "3-year bonds", "2030.", "15.", "2-3 years", "2030: a target"],
)
def test_a_figure_at_the_start_of_a_piece_is_whole(piece):
    assert agent.clean_for_speech(piece) == piece


@pytest.mark.parametrize("piece", ["1. Lenovo", "2) Lenovo", "3: Lenovo", "- Lenovo", "• Lenovo", "12. Lenovo", "1.Lenovo"])
def test_a_list_number_is_not_read_out(piece):
    assert agent.clean_for_speech(piece) == "Lenovo"


async def test_no_figure_loses_digits_wherever_the_reply_is_cut():
    import re

    text = "Solar and wind together, 58.7 gigawatts, 9.3 billion dollars, 375 billion riyals, 24.7 billion, by 2030. وبحلول 2030، 9.3 مليار دولار، و58.7 جيجاواط."
    wanted = re.findall(r"\d+(?:\.\d+)?", text)

    async def stream(size):
        for i in range(0, len(text), size):
            yield {"text": text[i : i + size]}

    for first in range(5, 60, 3):
        for size in (1, 3, 7):
            pieces = [e["text"] async for e in agent.speakable_chunks(stream(size), first_chunk_chars=first, soft_min_chars=first) if "text" in e]
            assert re.findall(r"\d+(?:\.\d+)?", " ".join(pieces)) == wanted, pieces


# ── misheard names ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("heard", "person"),
    [
        ("وين راح أميت مدها", "Amit Midha"),
        ("what is Stephan Hotzel's background", "Stefan Hoetzl"),
        ("tell me about Yasser Rumayan", "Yasir Al-Rumayyan"),
        ("وين كان يشتغل المحيصن", "Khaled AlMuhaisen"),
        ("كارستين هوبي وش منصبه", "Karsten Hoppe"),
        ("أنا أبغى أعرف وين راح أميت مدها", "Amit Midha"),
        ("My name is Sara, tell me about Stephan Hotzel", "Stefan Hoetzl"),
    ],
)
def test_a_misheard_name_is_recognised(heard, person):
    assert [p["en"] for p in knowledge.misheard_people(heard)] == [person]


@pytest.mark.parametrize(
    "said",
    ["Who is Karsten Hoppe?", "وش منصب خالد المحيسن؟", "I want a career at Alat", "وش علاقتكم مع كارير", "كم العمر المطلوب", "My name is Mohammed Al-Harbi", "My name is Mohammed Al-Turki", "اسمي خالد الفلاح", "أنا عبدالله السليمان", "معك فهد التونسي", "هل الأمير محمد بن سلمان رئيس مجلس الإدارة؟", "وش علاقة الملك سلمان بآلات", "What do you make?", ""],
)
def test_a_name_said_right_or_someone_else_gets_no_hint(said):
    assert knowledge.misheard_people(said) == []


def test_everyone_in_the_list_of_names_is_in_the_facts():
    surnames = [(p["ar"].split()[-1], p["en"].split()[-1]) for p, _, lang in knowledge._people() if lang == "ar"]
    assert [en for ar, en in surnames if ar not in knowledge.facts() or en not in knowledge.facts()] == []
