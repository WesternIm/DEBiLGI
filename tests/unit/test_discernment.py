"""Rebuild distinctions from evidence, including evidence against a prior hypothesis."""

from itertools import combinations, product
from random import Random

from debilgi.language import thinking
from debilgi.language.discernment import Observation, review


def rows(*records):
    return [
        Observation(str(i), key, value, f"{i}/{key}")
        for i, row in enumerate(records)
        for key, value in row.items()
    ]


def test_independent_descriptions_disagree_then_a_counterexample_selects_one():
    facts = rows(dict(a="1", b="1", out="x"), dict(a="2", b="2", out="y"), dict(a="1", b="2"))
    split = review(facts, "2", "out")
    assert split.guess is None and not split.ask
    assert {v.aspects for v in split.views} == {frozenset("a"), frozenset("b")}
    assert review(facts, "2", "out", require=frozenset("b")).guess == "y"
    facts.extend([Observation("3", k, v, "new") for k, v in dict(a="1", b="2", out="x").items()])
    revised = review(facts, "2", "out")
    assert revised.guess == "x"
    assert [v.aspects for v in revised.views] == [{"a"}]
    assert all(f.aspect != "b" for f in revised.evidence)
    assert not review(facts, "2", "out", require=frozenset("b")).guess


def test_question_separates_more_opposing_pairs_and_changes_with_context():
    facts = rows(
        dict(a="0", b="0", y="0"),
        dict(a="0", b="1", y="1"),
        dict(a="1", b="1", y="0"),
        dict(a="1", b="2", y="1"),
    )
    assert review(facts, "new", "y").ask == "b"
    facts.append(Observation("new", "b", "1", "first answer"))
    assert review(facts, "new", "y").ask == "a"
    facts.append(Observation("new", "a", "1", "second answer"))
    assert review(facts, "new", "y").guess == "0"
    assert review(facts, "new", "a").guess is None


def test_missing_contradictory_and_novel_are_not_false():
    facts = rows(dict(k="a", y="1"), dict(k="b", y="0"))
    assert review(facts, "2", "y").ask == "k"
    assert review([*facts, Observation("2", "k", "c", "new")], "2", "y").uncovered
    bad = Observation("0", "y", "0", "different")
    assert review([*facts, bad], "2", "y").conflict == ("0",)
    assert not review([f for f in facts if f.source != "0/k"], "2", "y").guess
    with thinking.of_a_turn(-1):
        assert review(facts, "2", "y").stopped


def test_composition_has_no_fixed_width_and_is_order_independent():
    rng = Random(661)
    for width in range(1, 7):
        keys = [str(rng.getrandbits(48)) for _ in range(width)]
        observations = []
        for i, values in enumerate(product("01", repeat=width)):
            outcome = str(values.count("1") % 2)
            observations.extend(
                Observation(str(i), k, v, str(i)) for k, v in zip(keys, values, strict=True)
            )
            observations.append(Observation(str(i), "result", outcome, str(i)))
        rng.shuffle(observations)
        observations.extend(Observation("x", k, "1", "given") for k in keys)
        result = review(observations, "x", "result")
        assert result.guess == str(width % 2)
        assert [v.aspects for v in result.views] == [set(keys)]


def test_minimal_sets_against_exhaustive_projection():
    rng = Random(734)
    for _ in range(100):
        records = [{k: rng.choice("01") for k in "abcdef"} for _ in range(8)]
        records[0]["f"] = "0"
        records[1]["f"] = "1"
        pairs = [(i, j) for i, j in combinations(records, 2) if i["f"] != j["f"]]
        expected = set()
        for width in range(1, 6):
            for cols in combinations("abcde", width):
                if all(any(i[c] != j[c] for c in cols) for i, j in pairs) and not any(
                    previous.issubset(cols) for previous in expected
                ):
                    expected.add(frozenset(cols))
        result = review(rows(*records), "new", "f")
        assert {v.aspects for v in result.views} == expected


def test_discovery_requires_a_connection_and_respects_the_known_case():
    from debilgi.language.discernment import discover

    observations = rows(dict(a="x", b="1", c="n"), dict(a="y", b="2", c="n"), dict(a="x"))
    assert not discover(observations, "absent")
    assert discover(observations, "2")["b"].guess == "1"
    assert "a" not in discover(observations, "2")
