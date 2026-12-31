"""His own tale: from one read tale into another at the same doing, with the one who began it."""

import pytest

from debilgi.language import own_tale, told_text


@pytest.fixture(autouse=True)
def thinking(monkeypatch):
    import os

    from debilgi.config import apply_thought_profile

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    kept = dict(os.environ)
    apply_thought_profile()
    yield
    os.environ.clear()  # (the switches turned on here are not left for the tests after)
    os.environ.update(kept)


def test_one_who_began_goes_on_in_the_other_tale():
    tales = {name: own_tale.events(name, told_text.read(text)) for name, text in {
        "а": "Девочка жила в лесу. Девочка пошла к реке. Девочка нашла ключ.",
        "б": "Старушка пошла в город. Старушка купила хлеб."}.items()}
    made = [own_tale.compose(tales, seed=seed) for seed in range(12)]
    crossed = [m for m in made if any(line.stepped for line in m)]
    assert crossed and all(line.text for m in made for line in m)
    assert any("Девочка купила хлеб" in line.text for m in crossed for line in m)


def test_nothing_read_nothing_told():
    assert own_tale.compose({}) == own_tale.compose({"а": []}) == []


def test_of_many_drafts_he_takes_one_that_comes_to_an_end():
    from debilgi.language import own_tale, told_text

    tales = {name: own_tale.events(name, told_text.read(text)) for name, text in {
        "a": "Рыбак жил у моря. Рыбак поймал щуку. Рыбак пошёл домой. Рыбак встретил соседа. "
             "Рыбак накормил кошку. Рыбак лёг спать.",
        "b": "Купец взял мешок. Купец пошёл в город. Купец встретил волка. Волк съел купца. "
             "Волк лёг спать."}.items()}
    told = own_tale.best(tales)
    assert told and told[-1].last and len({line.event.tale for line in told}) == 2
    again = own_tale.best(tales, before=[told])
    assert not again or sum(line in told for line in again) * 2 <= len(again)
