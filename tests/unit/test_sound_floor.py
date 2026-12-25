import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from debilgi.language.same_marks import visible_words
from debilgi.language.sound_floor import SoundFloor
from scripts.offline.sound_bench import build, strong_artificial
from scripts.offline.sound_shadow import sound_floor_enabled

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("lang", ("ru", "kk", "tr", "en"))
def test_writing_round_trips_without_projection_rewrite(lang):
    floor = SoundFloor.load(lang)
    text = "Дом\u0301 🙂 ¿Қазақ? café\n\u200d"
    writing = floor.encode(text)
    assert writing.level0 == text and len(writing.level1) == len(text)
    assert writing.level1[text.index("🙂")] is None
    assert len(floor.axes) >= 7 and all(len(v) == len(floor.axes) for v in floor.mapping.values())
    assert floor.distance("🙂", "🙃") == 1


def test_l0_does_not_merge_approximate_sounds_and_refines_per_language():
    floor = SoundFloor.load("ru")
    other = SoundFloor.load("ru")
    before = floor.active_axes
    for i, (a, b) in enumerate((("дом", "том"), ("кот", "год"), ("бочка", "почка"))):
        floor.observe_meaning(a, f"{i}a", source=f"image:{i}a")
        floor.observe_meaning(b, f"{i}b", source=f"image:{i}b")
        assert floor.encode(a).level0 != floor.encode(b).level0
        assert floor.distance(a, b) > 0
    assert len(floor.active_axes) > len(before)
    assert other.active_axes == before
    assert floor.distance("дом", "том") > other.distance("дом", "том")


def test_shuffle_preserves_vector_distribution_but_not_mapping():
    a = SoundFloor.load("tr")
    b = SoundFloor.load("tr", mode="shuffle", seed=91)
    c = SoundFloor.load("tr", mode="letters")
    assert sorted(a.mapping.values()) == sorted(b.mapping.values())
    assert a.mapping != b.mapping and c.vector("a") is None
    assert c.distance("a", "e") == 1


def experiment():
    # This fixture is a development world independent of external final seeds.
    floor, groups, tails = strong_artificial(3929, "real")
    lines = []
    for side, roots in enumerate(groups):
        for root in roots:
            lines.append("start " + root + " end")
            for j, pair in enumerate(tails[:3] if side else tails):
                signal = f"mark{chr(97 + j)}"
                lines.append(signal + " " + root + pair[side] + " " + signal)
    # Use raw lines; the lesson never contains a boundary inside a formed word.
    return build(floor, lines), tails[-1]


def test_shift_is_generalized_and_confirmed_on_unrelated_roots():
    model, (query, target) = experiment()
    cold = model.shift_candidates(query, reuse=False)
    cn = model.last_checks
    warm = model.shift_candidates(query, reuse=True)
    assert cold == warm and target in warm and model.last_checks < cn
    active = [f for f in model.formulas if target in f.apply_all(query, model.floor)]
    assert active and active[0].changes and active[0].literal is None
    rule = active[0]
    discovery = set(rule.discovery[0]["roots"])
    assert all(not discovery.intersection(w["roots"]) for w in rule.verified)
    assert all(query not in (w["first"], w["second"]) for w in rule.verified)
    json.dumps(model.explain(), ensure_ascii=False)


def test_real_observation_weakens_formula_guesses_do_not():
    model, (query, target) = experiment()
    rule = next(f for f in model.formulas if target in f.apply_all(query, model.floor))
    with pytest.raises(ValueError, match="external"):
        model.check_experience(rule.identity, query, "qq", source="self", kind="simulation")
    old = len(rule.verified)
    for i in range(old):
        assert model.check_experience(rule.identity, query, "qq", source=f"external:{i}") is False
    assert rule.identity not in {f.identity for f in model.formulas}
    assert any(row["id"] == rule.identity for row in model.withdrawn)
    assert len(model.reviews[rule.identity]) == old


def test_marks_tokenization_unchanged():
    from debilgi.language.marks import words

    text = "Фи́зика, үлкен？büyük 123 हिन्दी 😀"
    assert visible_words(text) == words(text)
    assert words(text)[:5] == ["Фи́зика", ",", "үлкен", "?", "büyük"]


def test_shadow_flag_does_not_follow_all_and_console_requires_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("DEBILGI_SOUND_FLOOR", raising=False)
    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    assert not sound_floor_enabled()
    training, query = tmp_path / "learning.txt", tmp_path / "query.txt"
    training.write_text("один дом\nу друг друга\n", encoding="utf8")
    query.write_text("дом том\n", encoding="utf8")
    cmd = [
        sys.executable,
        str(ROOT / "scripts/offline/seed_harness.py"),
        "sound-shadow",
        str(training),
        str(query),
    ]
    denied = subprocess.run(cmd, env=os.environ, capture_output=True, text=True)
    assert denied.returncode and "DEBILGI_SOUND_FLOOR=1" in denied.stderr
    result = subprocess.run(
        cmd,
        env={**os.environ, "DEBILGI_SOUND_FLOOR": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    rows = list(map(json.loads, result.stdout.splitlines()))
    assert [r["surface"] for r in rows] == ["дом", "том"]
    assert all("pymorphy_lemma" in r and "own_hypothesis" in r for r in rows)
