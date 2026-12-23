"""The weight of words (``DEBILGI_THOUGHT_WEIGHT``): signs learned from use, whom a word lands on,
play or attack, and what a third person is guessed to feel."""

import os
import random

import pytest

from debilgi.cognition import banter, word_weight
from debilgi.cognition.affect import felt_valence, hostility_cues, lexical_valence
from debilgi.cognition.word_weight import Landing, WordWeights, landings
from debilgi.social.signals import APPROVAL, AVERSION, DISAPPROVAL

W = WordWeights(
    {"тупой": -0.9, "дебил": -0.9, "добрый": 1.0, "обидно": -1.0, "расстроить": -0.9},
    {"молоко": False, "тупой": True, "дебил": True, "добрый": True, "красивый": True},
    100, "test")


@pytest.fixture(autouse=True)
def flags(monkeypatch, tmp_path):
    for name in [n for n in os.environ if n.startswith(("DEBILGI_THOUGHT", "DEBILGI_THINK"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_WEIGHT", "1")
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    word_weight._CACHE.clear()


# --- learning ----------------------------------------------------------------------------------

def _town(seed=0):
    """Lines of a made-up town: people judge with the words the agent knows and with three it does
    not («кравый» as the good ones, «буклый» as the bad ones); «шабля» is a thing everyone
    likes and nobody judges by, «молоко» only looks like «молодец»."""
    rng = random.Random(seed)
    good = [w for w in sorted(APPROVAL) if w.endswith("о") and w not in {"логично"}][:11] + [
        "хороший", "крутой", "отличный", "полезный", "разумный"]
    bad = [w for w in sorted(DISAPPROVAL | AVERSION) if w.endswith("о") and " " not in w] + [
        "плохой", "ужасный", "вредный", "мерзкий", "противный", "отвратительный"]
    things = [a + b + "ка" for a in ("бар", "вол", "гум", "дор", "зум", "лир", "мог", "нур")
              for b in ("ды", "зя", "лу", "мо", "ро", "ше")]
    said = []
    for n in range(9000):
        side, new = (good, "кравый") if rng.random() < 0.5 else (bad, "буклый")
        one = new if rng.random() < 0.2 else rng.choice(side)
        two = new if rng.random() < 0.2 else rng.choice(side)
        degree = rng.choice(["очень", "такой", "просто", "самый"])
        cry = rng.choice(["ура", "спасибо"] if side is good else ["жаль", "блин"])
        thing = rng.choice(["шабля", "молоко", *things])
        verb = rng.choice(["купил", "видел", "принёс"])
        said.append((n % 40, rng.choice([
            f"{degree} {one} и {two}", f"это {one} {cry}", f"{cry} {one}",
            f"я {verb} {thing} , {degree} {one}", f"он {verb} {thing} и {verb} {thing}"])))
    return said


def test_a_new_word_takes_the_side_of_the_judgements_it_is_used_like():
    learned = word_weight.build(_town())
    assert learned.signs["кравый"] > 0 > learned.signs["буклый"]
    assert "шабля" not in learned.signs and "молоко" not in learned.signs
    assert learned.judged["молоко"] is False


def test_with_too_few_known_judgements_nothing_is_learned():
    learned = word_weight.build(_town()[:60])
    assert learned.signs == {} and learned.judged == {}


def test_one_persons_words_teach_nothing():
    learned = word_weight.build([(1, text) for _, text in _town()])
    assert learned.signs == {}


# --- the sign of a phrase ----------------------------------------------------------------------

def test_a_lookalike_people_do_not_judge_by_has_no_sign():
    assert lexical_valence("я купил молоко") > 0  # by its likeness to «молодец»
    assert felt_valence("я купил молоко", W) is None
    assert felt_valence("красивая кошка", W) > 0  # a relative people do judge by keeps it


def test_a_learned_sign_speaks_for_a_word_that_had_none_and_named_words_keep_theirs():
    assert lexical_valence("ты тупой") is None and felt_valence("ты тупой", W) < 0
    assert felt_valence("это плохо", W) == lexical_valence("это плохо")
    assert felt_valence("ты тупой", None) is None


# --- whom it lands on --------------------------------------------------------------------------

@pytest.mark.parametrize(("text", "on", "whom"), [
    ("ты тупой", "addressee", None), ("ты тупой человек", "addressee", None),
    ("дебил, иди сюда", "addressee", None), ("тупой нож", "thing", "нож"),
    ("этот нож тупой", "thing", "нож"), ("ты купил тупой нож", "thing", "нож"),
    ("у тебя тупая игра", "thing", "игра"), ("Петя тупой", "person", "петя"),
    ("этот дебил опять ушёл", "person", "дебил"), ("я тупой", "speaker", None),
])
def test_a_word_lands_on_what_it_is_said_about(text, on, whom):
    assert [(x.on, x.whom) for x in landings(text, W)] == [(on, whom)]


def test_not_turns_the_sign_round_and_called_so_is_the_one_it_was_done_to():
    assert landings("ты не тупой", W) == (Landing("тупой", 0.9, "addressee", None),)
    assert [(x.on, x.whom) for x in landings("Вася назвал Петю дебилом", W)] == [
        ("person", "петя")]
    assert landings("не будь дебилом", W) == ()


# --- an attack ---------------------------------------------------------------------------------

def test_only_a_bad_word_that_lands_on_the_addressee_is_an_attack():
    assert hostility_cues("ты тупой", False, None, W) == ("weight:тупой",)
    for text in ("тупой нож", "ты купил тупой нож", "Петя тупой", "ты не тупой", "ты тупой?",
                 "у тебя тупая игра", "ты добрый"):
        assert hostility_cues(text, False, None, W) == (), text
    # a word learned to be good is no attack even in a heated talk
    assert hostility_cues("ты добрый", True) and not hostility_cues("ты добрый", True, None, W)


def test_a_word_outside_any_clause_does_not_break_the_reading():
    for text in ("ты \n\n тупой: 1) дурак 2) https://x.yz дурак", "(дурак) ты", "ты; ; дурак"):
        hostility_cues(text, True, None, W)


# --- play or attack ----------------------------------------------------------------------------

@pytest.mark.parametrize(("answer", "reading"), [
    ("сам дебил ахах", banter.PLAY), ("ахах", banter.PLAY), ("сам ты дебил", banter.HURT),
    ("мне обидно", banter.HURT), ("обидно", banter.HURT), ("пошли в доту", None), ("", None),
    ("нож тупой", None),
])
def test_how_a_jab_went_down(answer, reading):
    assert banter.taken("ты дебил", answer, W) == reading


@pytest.mark.parametrize(("answer", "reading"), [
    ("мне обидно", banter.HURT), ("сам ты дебил", banter.HURT), ("сам дебил ахах", banter.PLAY),
    ("пошли в доту", banter.PLAY), (None, banter.PLAY)])
def test_the_laugh_of_whoever_throws_a_jab_does_not_answer_for_the_other(answer, reading):
    assert banter.taken("ты тупой ахаха", answer, W) == reading


def test_laughing_at_someone_who_is_hurt_makes_no_friends():
    pair = banter.Pair()
    for _ in range(3):
        assert pair.read("ты тупой ахаха", "мне обидно", W) == banter.HURT
    assert (pair.laughed, pair.hurt, pair.plays) == (0, 3, False)
    alone = banter.Pair()
    for _ in range(3):
        alone.read("ты тупой ахаха", "пошли в доту", W)
    assert alone.laughed == 0 and not alone.plays


def test_friends_may_return_a_jab_with_a_straight_face():
    assert banter.taken("ты дебил", "сам ты дебил", W, playing=True) == banter.PLAY


def test_two_laughs_make_a_pair_play_and_one_hurt_ends_it():
    said = [(1, "ты дебил", 2, "ахах"), (2, "ты тупой", 1, "сам дебил ахах"),
            (1, "ты дебил", 2, "сам ты дебил"), (1, "ты тупой", 2, "мне обидно"),
            (1, "ты дебил", 2, "сам ты дебил"), (3, "ты дебил", 2, "сам ты дебил"),
            (1, "привет", 2, "привет")]
    assert banter.read_exchanges(said, W) == [
        banter.PLAY, banter.PLAY, banter.PLAY, banter.HURT, banter.HURT, banter.HURT, False]


def test_friends_who_stop_laughing_are_not_playing_any_more():
    laughed = [(1, "ты дебил ахах", 2, "ахах")] * 5
    straight = [(1, "ты дебил", 2, "сам ты дебил")] * 4
    assert banter.read_exchanges(laughed + straight, W)[5:] == [
        banter.PLAY, banter.PLAY, banter.HURT, banter.HURT]


# --- what a third person feels -----------------------------------------------------------------

@pytest.mark.parametrize(("verb", "sign"), [
    ("обидеться", -1), ("понравиться", 1), ("расстроиться", -1), ("вернуться", None),
    ("работать", None)])
def test_a_feeling_is_known_by_the_state_it_is_kin_to(verb, sign):
    assert word_weight.feeling_sign(verb, W) == sign


# --- where it is kept --------------------------------------------------------------------------

def test_off_there_are_no_weights_and_on_the_server_speaks_before_the_book(monkeypatch):
    WordWeights({"тупой": -0.9, "жёсткий": -0.8}, {"тупой": True, "жёсткий": True}, 9, "b").save(
        word_weight.book_path())
    assert word_weight.for_guild(5).signs["жёсткий"] < 0
    # here nobody judges by «жёсткий» and «тупой» leans the other way; the rest is as in the book
    WordWeights({"тупой": 0.8}, {"жёсткий": False, "тупой": True}, 9, "s").save(
        word_weight.weights_path(5))
    assert word_weight.for_guild(5).signs == {"тупой": 0.8}
    assert set(word_weight.for_guild(6).signs) == {"тупой", "жёсткий"}
    monkeypatch.delenv("DEBILGI_THOUGHT_WEIGHT")
    assert word_weight.for_guild(5) is None


# --- whom a word lands on, through the roles --------------------------------------------------

@pytest.mark.parametrize(("line", "lands"), [
    ("тупой", [("тупой", -1, "addressee", None)]),
    ("не тупой", [("тупой", 1, "addressee", None)]),
    ("тупой, но добрый", [("тупой", -1, "addressee", None), ("добрый", 1, "addressee", None)]),
    ("ты не дебил, а добрый", [("дебил", 1, "addressee", None), ("добрый", 1, "addressee", None)]),
    ("Петя не дебил, а добрый", [("дебил", 1, "person", "петя"), ("добрый", 1, "person", "петя")]),
    ("ты дебил, а Петя добрый", [("дебил", -1, "addressee", None), ("добрый", 1, "person", "петя")]),
    ("я тупой, но добрый", [("тупой", -1, "speaker", None), ("добрый", 1, "speaker", None)]),
    ("тупой нож", [("тупой", -1, "thing", "нож")]),
    ("Петя пришёл, а дебил ушёл", [("дебил", -1, "person", "дебил")]),
])
def test_a_quality_alone_is_the_hearers_and_one_after_but_goes_on_about_the_same(
        monkeypatch, line, lands):
    monkeypatch.setenv("DEBILGI_THOUGHT_WHOLE_LINE", "1")
    assert [(x.lemma, 1 if x.sign > 0 else -1, x.on, x.whom) for x in landings(line, W)] == lands
