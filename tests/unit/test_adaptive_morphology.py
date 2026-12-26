"""External observations only. No example below is part of a production rule."""

from dataclasses import replace
from time import monotonic

import pytest

from debilgi.language.adaptive_morphology import (
    AdaptiveBackend,
    Block,
    Budget,
    MorphTool,
    Observation,
)
from debilgi.language.morphology import (
    MorphologyFacade,
    RussianMorphology,
    configured_morphology,
)

X = (("slot", "a"),)
Y = (("slot", "b"),)
Z = (("slot", "c"),)


def pair(s, f, tags=X, **kwargs):
    return Observation(f"{s}/{f}/{tags}", s, f, tags, "corpus", **kwargs)


def regular():
    tool = MorphTool()
    tool.observe(pair(s, s + "z") for s in ("ram", "kam", "pam", "fol", "kol", "sol"))
    return tool


@pytest.mark.parametrize(
    ("stem", "form", "bridge", "ending"),
    [
        ("сон", "сна", "н", "а"),
        ("кітап", "кітабы", "", "ы"),
        ("ev", "evler", "", "ler"),
    ],
)
def test_boundary(stem, form, bridge, ending):
    edit = Block.learn(stem, form)
    assert (edit.bridge, edit.ending) == (bridge, ending)
    assert edit.apply(stem, False) == form
    assert edit.apply(form, True) == stem


def test_zero_prefix_and_exception_are_literal():
    tool = regular()
    tool.observe(
        [pair("человек", "люди"), pair("идти", "шёл"), pair("go", "went"), pair("dam", "other")]
    )
    for s, f in (("человек", "люди"), ("идти", "шёл"), ("go", "went"), ("dam", "other")):
        result = tool.inverse(s, X)
        assert result.choice("form") == f
        assert not result.alternatives[0].blocks
        assert tool.forward(f).choice() == s
    assert tool.inverse("nam", X).choice("form") is None
    assert tool.inverse("bol", X).choice("form") == "bolz"


def test_paths_and_epoch():
    tool = MorphTool()
    for stem in ("көл", "гүл", "жер"):
        tool.observe_path(
            [
                pair(stem, stem + "лер"),
                pair(stem + "лер", stem + "лерім", Y),
                pair(stem + "лерім", stem + "лерімде", Z),
            ]
        )
    result = tool.compose("үй", (X, Y, Z))
    assert result.choice("form") == "үйлерімде"
    c = result.alternatives[0]
    assert tool.read_chain(c) == "үй"
    assert c.cost == 3 and c.status == "hypothesis"
    assert tool.forward("үйлерімде", compound=True).choice() == "үй"
    assert not tool.forward("үйлерімде", compound=True, budget=Budget(1)).complete
    assert tool.read_chain(c, budget=Budget(0)) is None
    tool.observe([replace(pair("көл", "көлX"), origin="correction")])
    assert tool.read_chain(c) is None
    assert not tool.forward("үйлерімде", compound=True).choice()
    with pytest.raises(ValueError):
        tool.observe_path([pair("a", "az"), pair("b", "bz")])


def test_external_only_no_repetition_and_no_self_training():
    tool = MorphTool()
    observation = pair("walk", "walked")
    for bad in (
        replace(observation, origin="self"),
        replace(observation, origin="pymorphy"),
        replace(observation, status="imagined"),
        replace(observation, status="negated"),
        replace(observation, status="hypothesis"),
        replace(observation, source=""),
    ):
        with pytest.raises(ValueError):
            tool.observe([observation, bad])
        assert not tool.epoch
    tool.observe([observation] * 20)
    tool.observe([observation])
    assert tool.epoch == 1
    assert not tool.inverse("help", X).choice("form")
    before = tool.sources.copy()
    for _ in range(50):
        tool.forward("walked")
        tool.inverse("walk", X)
    assert before == tool.sources and tool.epoch == 1


@pytest.mark.parametrize("stem", ["ram", "vam"])
def test_drift(stem):
    tool = regular()
    tool.observe([pair(s, s + "i", Y) for s in ("rup", "dup", "sup")])
    old = tool.inverse("nam", X).alternatives[0]
    assert old.form == "namz"
    tool.observe([replace(pair(stem, stem + "y"), origin="correction")])
    assert tool.quarantine and not tool.current(old)
    assert not tool.read_chain(old)
    assert tool.inverse(stem, X).choice("form") == stem + "y"
    for other in ("jam", "nam", "wol"):
        assert tool.inverse(other, X).choice("form") is None
        assert tool.forward(other + "z").choice() is None
    assert tool.inverse("kup", Y).choice("form") == "kupi"


def test_homonyms_chain_and_roles():
    tool = MorphTool()
    tool.observe(
        [
            pair("saw", "saw", X, role="thing"),
            pair("see", "saw", Y, role="doing", previous=Z),
            pair("we", "we", Z),
        ]
    )
    assert {c.stem for c in tool.forward("saw").alternatives} == {"saw", "see"}
    assert tool.forward("saw").choice() is None
    assert AdaptiveBackend(tool).best("saw") is None
    assert tool.joint(["saw"], k=1)[0].choice() is None
    assert tool.joint(["we", "saw"])[1].choice() == "see"
    assert tool.joint(["saw"], roles=[("thing", 1)])[0].choice() == "saw"
    assert not tool.joint(["we", "saw"], budget=Budget(1))[1].complete


def test_deadline_and_fuel_never_report_partial_as_complete():
    tool = regular()
    for result in [
        tool.forward("ramz", budget=Budget(0)),
        tool.inverse("ram", X, budget=Budget(deadline=monotonic() - 1)),
        tool.compose("ram", (X, Y), budget=Budget(1)),
    ]:
        assert not result.complete and not result.choice()
    assert tool.forward("vamz").choice() == "vam"


def test_shadow_and_guarded_facade(caplog):
    tool = regular()
    tool.observe([pair("unknown", "дом"), pair("abc", "RTX")])
    backend = AdaptiveBackend(tool)
    old = RussianMorphology()
    shadow = MorphologyFacade(backend, "shadow")
    caplog.set_level("INFO", logger="debilgi.morphology_disambiguation")
    for method, args in [
        ("parse_word", ("дом",)),
        ("best", ("дом",)),
        ("guessed", ("дом",)),
        ("knows", ("дом",)),
        ("reading_in_context", ("дом", "это дом")),
        ("inflect", ("дом",)),
    ]:
        assert getattr(shadow, method)(*args) == getattr(old, method)(*args)
    assert "shadow disagreement" in caplog.text
    assert "unknown" not in caplog.text
    trial = MorphologyFacade(backend, "adaptive_guessed")
    assert trial.best("дом") == old.best("дом")
    assert trial.best("RTX").lemma == "abc"
    assert trial.inflect("RTX", number="plural") == old.inflect("RTX", number="plural")
    assert backend.inflect("abc", slot="a") == "RTX"


def test_explicit_operator_lesson(tmp_path, monkeypatch):
    path = tmp_path / "lesson"
    path.write_text(
        '{"origin":"corpus","source":"a","stem":"xyz","form":"RTX","features":{"slot":"tag"}}\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("DEBILGI_MORPHOLOGY_BACKEND", "adaptive_guessed")
    monkeypatch.setenv("DEBILGI_MORPHOLOGY_LESSON", str(path))
    assert configured_morphology().best("RTX").lemma == "xyz"


def test_observed_roles_from_marks_disambiguate_unseen_sentence():
    from debilgi.language.marks import LanguageMarks, Telling

    marks = LanguageMarks.learn(
        [
            (a + " " + b, Telling(((a, "who"), (b, "doing"))))
            for a in ("we", "they", "you")
            for b in ("run", "eat", "play", "stay", "see")
        ]
    )
    tool = MorphTool()
    tool.observe([pair("saw", "saw", X, role="who"), pair("see", "saw", Y, role="doing")])
    adapter = AdaptiveBackend(tool, marks)
    assert adapter.best("saw") is None
    assert adapter.reading_in_context("saw", "we saw").lemma == "see"
    assert adapter.reading_in_context("saw", "saw we").lemma == "saw"


def test_shadow_failures_are_isolated(monkeypatch):
    backend = AdaptiveBackend(regular())
    shadow = MorphologyFacade(backend, "shadow")

    def broken(word):
        raise ValueError(word)

    monkeypatch.setattr(backend, "best", broken)
    assert shadow.best("дом") == RussianMorphology().best("дом")


def test_replay_of_retired_evidence_is_rejected():
    tool = regular()
    old = pair("ram", "ramz")
    tool.observe([replace(pair("ram", "rama"), origin="correction")])
    with pytest.raises(ValueError):
        tool.observe([old])
    assert old.source in tool.retired
    assert tool.inverse("ram", X).choice("form") == "rama"


def test_abstention_has_distinct_causes():
    tool = MorphTool()
    assert tool.inverse("x", X).reason == "insufficient"
    tool.observe([pair("go", "went")])
    assert tool.inverse("x", X).reason == "unsupported"
    tool = regular()
    tool.observe([pair("dam", "other")])
    split = tool.inverse("nam", X)
    assert split.reason == "conflict" and split.alternatives and not split.choice("form")


def test_nonlocal_symbol_class_from_adjacent_counts():
    tool = MorphTool()
    tool.observe(
        [pair(w, w + "lar") for w in ("kala", "dara", "mala")]
        + [pair(w, w + "ler") for w in ("kele", "dere", "mele")]
    )
    assert tool.inverse("garst", X).choice("form") == "garstlar"
    assert tool.inverse("gerst", X).choice("form") == "gerstler"


@pytest.mark.parametrize(
    ("examples", "stem", "form"),
    [
        ([("зон", "зна"), ("рон", "рна"), ("дон", "дна")], "сон", "сна"),
        ([("жауап", "жауабы"), ("қап", "қабы"), ("тарап", "тарабы")], "кітап", "кітабы"),
    ],
)
def test_held_boundary_edits(examples, stem, form):
    tool = MorphTool()
    tool.observe(pair(a, b) for a, b in examples)
    assert tool.forward(form).choice() == stem
    assert tool.inverse(stem, X).choice("form") == form
