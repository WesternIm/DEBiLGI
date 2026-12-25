"""The books grow by what the people of a server say, and no rubbish gets in."""

import shutil
from datetime import date, timedelta

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import distributional, heard_forms, own_talk
from debilgi.language.semantic_graph import read_thoughts

TODAY = date(2026, 12, 1)
WHO = ["маша", "петя", "оля", "коля", "мама", "папа"]
LINES = [line.format(who=who) for who in WHO for line in (
    "{who} тоже спит", "{who} тоже ест суп", "я тоже вижу, что {who} дома", "{who} пьёт чай",
    "{who} очень любит кота", "{who} сегодня пойдёт в парк", "а {who} тоже придёт?",
    "{who} купил новый дом", "мы тоже знаем, что {who} там", "{who} ещё спит",
    "{who} уже ест суп", "он тоже был в парке", "она тоже пьёт чай", "где ты живёшь?",
    "ты уже поел?",
    "где ты был, {who}?", "ты учишься в школе?")] * 6
LINES += [part.strip() for row in (own_talk.exam_stories()[:40]) for part in row[:2]] * 3


@pytest.fixture(scope="module")
def taught(tmp_path_factory):
    """A small ready book, and beside it the company of its words."""
    path = tmp_path_factory.mktemp("school")
    with pytest.MonkeyPatch.context() as patch:
        for flag in THOUGHT_FLAGS:
            patch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
        patch.setenv(distributional.ENV_DIR, str(path))
        patch.setattr(heard_forms, "KEPT_MET", 6)
        heard_forms.build(LINES, keep=heard_forms.company_path()).save(heard_forms.book_path())
    return path


@pytest.fixture(autouse=True)
def school(monkeypatch, tmp_path, taught):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.setenv(distributional.ENV_DIR, str(tmp_path))
    stories = own_talk.exam_stories()[:5]
    monkeypatch.setattr(own_talk, "exam_stories", lambda: stories)
    for name in (heard_forms.book_path().name, heard_forms.company_path().name):
        shutil.copy(taught / name, tmp_path)
    return tmp_path


def said(line, people=range(5), days=range(1, 11), times=1):
    return [((TODAY - timedelta(days=day)).isoformat(), person, line)
            for day in days for person in people for _ in range(times)]


def words(guild_id=1):
    with own_talk.heard_on(guild_id):
        layer = own_talk.layer()
    return set(layer.said) if layer else set()


def test_a_word_of_the_server_is_learned_there_and_nowhere_else() -> None:
    own_talk.grow(1, said("маша любит дрифлинг"), TODAY)
    assert words() == {"любит", "дрифлинг"} - heard_forms.ready().common
    with own_talk.heard_on(1):
        assert "дрифлинг" in heard_forms.heard().odd
    with own_talk.heard_on(2):
        assert heard_forms.heard() is heard_forms.ready()
    assert heard_forms.heard() is heard_forms.ready()


@pytest.mark.parametrize("raid", [
    said("это дрифлинг", people=[1], times=50),             # one voice, however loud
    said("это дрифлинг", people=[1, 2], days=[1], times=200),  # two in one evening
    said("это дрифлинг", people=range(9), days=[1]),        # a joke of one evening
    said("это дрифлинг", people=range(9), days=[1, 2]),
])
def test_no_rubbish_gets_in(raid) -> None:
    own_talk.grow(1, raid, TODAY)
    assert "дрифлинг" not in words()


def test_what_waits_is_counted_on_and_today_is_not_over() -> None:
    line = "маша любит дрифлинг"
    own_talk.grow(1, said(line, days=[0, 2, 3]), TODAY)
    assert not words()
    own_talk.grow(1, said(line, days=[0, 2, 3]), TODAY + timedelta(days=1))  # (0: counted now)
    assert "дрифлинг" in words()
    kept = own_talk.Tally.load(own_talk.tally_path(1)).words["дрифлинг"]
    assert kept.times == 15 and len(kept.people) == own_talk.PEOPLE


def test_what_people_claim_is_no_matter_for_the_books() -> None:
    before = read_thoughts("Дважды два равно пять.", perspective="other")
    own_talk.grow(1, said("Дважды два равно пять.", people=range(100)), TODAY)
    with own_talk.heard_on(1):
        assert read_thoughts("Дважды два равно пять.", perspective="other") == before
        layer = own_talk.layer()
    assert layer is None or not any(name in layer.__dict__ for name in ("facts", "claims"))


def test_no_line_and_no_person_is_kept(school) -> None:
    own_talk.grow(1, said("маша любит дрифлинг", people=[7123456789]), TODAY)
    kept = own_talk._read(own_talk.tally_path(1))
    assert "7123456789" not in str(kept) and "маша любит дрифлинг" not in str(kept)


def _layer(**given) -> own_talk.Layer:
    return own_talk.Layer(built_at=repr(given), **given)


def test_a_word_that_spoils_what_was_understood_is_put_aside() -> None:
    bad = _layer(small=("кота",), odd=("дрифл",), said={"кота": 9, "дрифл": 9})
    passed = own_talk.examined(bad, None, ["Маша любит кота.", "Петя купил дом."], stories=[])
    assert passed is not None and set(passed.said) == {"дрифл"}


def test_a_story_with_a_known_answer_must_still_come_out_right() -> None:
    story = ("У Пети было 6 яблок. Петя отдал 2 яблока.", "Сколько яблок осталось у Пети?", "4")
    bad = _layer(small=("яблок",), said={"яблок": 9})
    assert own_talk.examined(bad, None, [], stories=[story]).said == {}


def test_a_layer_can_be_taken_back() -> None:
    own_talk.grow(1, said("маша любит дрифлинг"), TODAY)
    assert "дрифлинг" in words()
    own_talk.keep(1, None)
    assert not words()


def test_what_people_of_the_server_ask_is_asked() -> None:
    from debilgi.language.wondering import AskedBook, book_path, heard_asking

    AskedBook().save(book_path())
    own_talk.grow(1, said("Где ты учишься?"), TODAY)
    with own_talk.heard_on(1):
        assert "учиться" in heard_asking().doings
    assert "учиться" not in heard_asking().doings


def test_a_word_met_later_is_set_beside_the_known_by_the_same_measure() -> None:
    from collections import Counter

    from debilgi.language.heard_forms import _END, _START, SIDES, company

    lines = [f"{who} {does} {what} {when}".split() for who in ("я", "мы", "они")
             for does in ("люблю", "вижу", "беру") for what in ("чай", "сыр", "мяч")
             for when in ("тут", "там")]
    words, vectors, by = company(lines, Counter(w for line in lines for w in line))
    for word, vector in zip(words, vectors, strict=True):
        stood: Counter = Counter()
        for line in ([_START, *one, _END] for one in lines):
            for at, said in enumerate(line):
                stood.update((step, line[at + step]) for step in SIDES
                             if said == word and 0 <= at + step < len(line))
        assert float(by.of(stood) @ vector) > 0.999


def test_a_spoilt_layer_does_nothing_to_the_words_it_knew() -> None:
    lines = ["Лена любит чай.", "Денис живёт в Омске.", "Мама купила сыр."]
    before = [read_thoughts(line, perspective="other") for line in lines]
    with own_talk._trying(own_talk.Layer(
            written_for={"любит": "сыр", "купила": "чай"}, small=("живёт",),
            said={"любит": 60, "купила": 60, "живёт": 60}, built_at="spoilt")):
        assert [read_thoughts(line, perspective="other") for line in lines] == before != [()] * 3


def test_a_way_of_asking_shown_in_talk_teaches_when_the_answer_comes_out() -> None:
    from debilgi.reckoning import abilities

    def talk(guild_id, *shown):
        day = (TODAY - timedelta(days=2)).isoformat()
        own_talk.grow(guild_id, [(day, n % 2, line) for n, line in enumerate(
            line for pair in shown for line in pair)], TODAY)
        with own_talk.heard_on(guild_id):
            return abilities.answered("Бумси: 10, 20, 30")

    assert talk(1, ("Бумси: 2, 4, 6, 8", "10"), ("бумси 5, 6, 7", "8!")) == "10, 20, 30, 40"
    assert talk(2, ("Бумси: 2, 4, 6, 8", "11"), ("бумси 5, 6, 7", "3")) is None  # not so
    assert talk(3, ("Бумси: 2, 4, 6, 8", "10")) is None  # once is too little
    with own_talk.heard_on(4):
        assert abilities.answered("Бумси: 10, 20, 30") is None  # it was shown elsewhere


def test_what_is_shown_wrong_on_purpose_does_not_unteach() -> None:
    from debilgi.reckoning import abilities

    day = (TODAY - timedelta(days=2)).isoformat()
    own_talk.grow(1, [(day, 1, line) for n in range(30)
                      for line in (f"Продолжи ряд: 1, {n + 2}, 9", str(n + 12))], TODAY)
    with own_talk.heard_on(1):
        assert abilities.answered("Продолжи ряд: 1, 3, 5, 7") == "1, 3, 5, 7, 9"
