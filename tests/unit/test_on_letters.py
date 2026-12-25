"""What stands on a letter belongs to its word, in whatever script."""

from __future__ import annotations

import random
import unicodedata

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.concept_web import ConceptWeb
from debilgi.language.entities import render_message_content
from debilgi.language.marks import words
from debilgi.language.same_marks import bare, without_accents
from debilgi.language.tokenizer import tokenize


@pytest.fixture
def _on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize("line, many", [
    ("بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ", 4), ("हिन्दी भाषा", 2), ("שָׁלוֹם עוֹלָם", 2),
    ("ฉันเป็นนักเรียน", 1), ("Фи́зика изучает природу", 3)])
def test_a_word_stays_whole(line, many) -> None:
    assert len(words(line)) == len(tokenize(line)) == many


def test_an_accent_is_no_letter_and_a_letter_of_two_signs_is_one() -> None:
    assert without_accents("Фи́зика и меха́ника") == "Физика и механика"
    apart = unicodedata.normalize("NFD", "Андрей йод ёлка")
    assert apart != "Андрей йод ёлка" and without_accents(apart) == "Андрей йод ёлка"
    assert render_message_content("Фи́зика", {}) == "Физика"
    # vowels and points are more than accents, and an emoji is left as it is
    for line in ("بِسْمِ", "हिन्दी", "❤️ 1️⃣", "x² + 1", "café"):
        assert without_accents(line) == line
    assert bare("بِسْمِ") == "بسم" and bare("й") == "й"


@pytest.mark.usefixtures("_on")
def test_a_stressed_word_makes_no_false_fact() -> None:
    from debilgi.language.productive_nlg import realize_thought
    from debilgi.language.semantic_graph import extract_meanings

    assert [realize_thought(t)[0].text for r in extract_meanings("Фи́зика изучает природу.", "e")
            for t in r.conclusions] == ["Физика изучает природу."]


VERBS = {"يَقْرَأُ": "читает", "يَكْتُبُ": "пишет", "يَفْهَمُ": "понимает", "يَرَى": "видит"}
WHO = {"الرَّسُول": "Посланник", "الْمُعَلِّم": "Учитель", "الطَّالِب": "Ученик", "الْوَلَد": "Мальчик"}
WHAT = {"الْكِتَاب": "книгу", "الرِّسَالَة": "письмо", "الدَّرْس": "урок", "النُّور": "свет"}


@pytest.fixture(params=[(True, False), (False, True), (True, True)])
def arabic(request, monkeypatch):
    """A web that heard Arabic, the doing first; and how a line is written to it then."""
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    lesson = [(f"{no}{verb} {who}ُ {what}َ .",
               f"{WHO[who]} {'не ' * bool(no)}{VERBS[verb]} {WHAT[what]}.")
              for no in ("", "لَا ") for verb in VERBS for who in WHO for what in WHAT]
    random.Random(1).shuffle(lesson)
    lesson = lesson[:40] + [
        ("يَسِيرُ الْوَلَدُ فِي الْأَرْضِ .", "Мальчик идёт по земле."),
        ("يَسِيرُ الطَّالِبُ فِي الْأَرْضِ .", "Ученик идёт по земле."),
        ("يَرَى الْوَلَدُ النَّاسَ .", "Мальчик видит людей."),
        ("يَفْهَمُ الْمُعَلِّمُ النَّاسَ .", "Учитель понимает людей.")]
    taught, told = ((lambda line: line) if whole else bare for whole in request.param)
    web = ConceptWeb()
    web.learn_language("ar", [(taught(line), said) for line, said in lesson])
    return web, told


@pytest.mark.parametrize("line, asked, said", [
    # said as Russian said it in the lesson: neither «в земле» nor «человека»
    ("يَسِيرُ الرَّسُولُ فِي الْأَرْضِ .", "Где идёт посланник?", "Посланник идёт по земле."),
    ("لَا يَرَى الرَّسُولُ النَّاسَ .", "Посланник видит людей?", "Посланник не видит людей."),
    # «not» is said by a word of its own here, so without it nothing is denied
    ("يَفْهَمُ الرَّسُولُ الرِّسَالَةَ .", "Что понимает посланник?", "Посланник понимает письмо."),
])
def test_with_signs_or_without_it_is_one_word(arabic, line, asked, said) -> None:
    web, told = arabic
    web.tell(told(line), "ar")
    assert web.say(web.ask(asked, "ru"), "ru") == said


@pytest.mark.parametrize("line, heard", [
    ("𐇑𐇛𐇜 𐇧𐇷𐇛", ["𐇑𐇛𐇜", "𐇧𐇷𐇛"]),  # the Phaistos disc: no letters to Unicode, a line of writing
    ("⠓⠑⠇⠇⠕", ["⠓⠑⠇⠇⠕"]),
    ("ок 😂😂 ♥♥", ["ок", "😂", "😂", "♥", "♥"]),
    ("🇰🇿🇷🇺", list("🇰🇿🇷🇺")),
    ("5㎏→6㎏", ["5", "㎏", "→", "6", "㎏"]),
])
def test_what_is_written_in_lines_is_words_and_pictures_are_not(line, heard) -> None:
    assert words(line) == heard


@pytest.mark.usefixtures("_on")
def test_a_writing_with_no_letters_is_learned_like_any_other() -> None:
    signs = dict(zip("абвгдежзийклмнопрстуфхцчшщъыьэюя", map(chr, range(0x101D0, 0x101F0)),
                     strict=True))

    def disc(line):
        return "".join(signs.get(c, c) for c in line)
    who = {"капо": "Кот", "неру": "Пёс", "сиба": "Мальчик", "тодэ": "Учитель"}
    does = {"гумы": "видит", "ледю": "ищет", "вохи": "берёт"}
    what = {"рицо": "хлеб", "фана": "книгу", "чуше": "воду", "зяйо": "камень"}
    lesson = [(disc(f"{w}ш {o}м {d}"), f"{who[w]} {does[d]} {what[o]}.")
              for w in who for d in does for o in what]
    random.Random(2).shuffle(lesson)
    new, told = lesson[0]
    web = ConceptWeb()
    web.learn_language("disc", lesson[1:])
    web.tell(new, "disc")
    asked = f"Кто {' '.join(told.split()[1:])[:-1]}?"
    assert web.say(web.ask(asked, "ru"), "ru") == told
