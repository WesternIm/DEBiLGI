"""Бенчмарк на вымышленных словах: does the agent make concepts of its own?

A small world of made-up words, so that nothing the agent knows of Russian can help:
three kinds of things («фепы», «зоры», «типы») share what they do and where they live, a fourth
(«гуки») lives otherwise. Then a new word («кепы») is met in only part of those places. The
bench asks, with the agent's own mechanisms and nothing written for it:

1. группа — does it see «кепы» as like «фепы», «зоры», «типы» and not «гуки»;
2. вид — when people said what the three are, does it guess that of «кепы» too;
3. безымянное понятие — with no such word said, does it hold the group as a concept anyway;
   and when one member only is named, does the name go to the whole group («название группы»);
4. свойство — does it expect of «кепы» what the group does and «кепы» were never seen doing;
5. объяснение — can it say what a guess rests on;
6. исключение — when «кепы» turn out otherwise, does the guess give way;
7. другие слова — the same with every word replaced by other made-up words;
8. без слов — the same on concept numbers (concept_bench.Bindings).

Against a plain memory, which answers only what it was told. Prints one line per check.
Run: PYTHONPATH=src python scripts/offline/fictional_bench.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path

for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE",
             "CONCEPTS", "IMAGE"):
    os.environ.setdefault(f"DEBILGI_THOUGHT_{flag}", "1")

from debilgi.language.semantic_graph import (  # noqa: E402
    alike_words,
    image_guess,
    moves_on_records,
    read_thoughts,
    thought_kinds,
    unnamed_concepts,
    word_images,
)

WORLD = {
    "group": ("феп", "моф", "хлуп"), "other": "гук", "new": "кеп",
    "lines": ("фепы мируют дрюки", "мофы мируют дрюки", "хлупы мируют дрюки",
              "фепы живут в норах", "мофы живут в норах", "хлупы живут в норах",
              "фепы синеют", "мофы синеют", "хлупы синеют",
              "гуки едят камни", "гуки живут в горах", "гуки краснеют",
              "кепы мируют дрюки", "кепы живут в норах"),
    "kinds": ("фепы — звери", "мофы — звери", "хлупы — звери", "гуки — камни"),
    "kind": "зверь", "ask": "кепы синеют?", "deny": "кепы не синеют",
}
# the same world in other made-up words (chosen so that the reader takes none for a name:
# «зоры» it reads as the name «Зора», «ланы» beside «Лана»)
RENAME = {"феп": "брюм", "моф": "чеп", "хлуп": "дрым", "гук": "глум", "кеп": "кроп",
          "мируют": "трамят", "дрюки": "крюфы", "норах": "лужах", "синеют": "желтеют",
          "едят": "носят", "камни": "щепки", "горах": "оврагах", "краснеют": "темнеют",
          "звери": "твари", "фепы": "брюмы", "мофы": "чепы", "хлупы": "дрымы", "гуки": "глумы",
          "кепы": "кропы", "зверь": "тварь"}


def renamed(world):
    def swap(text):
        def one(word):
            bare = word.rstrip("?.!")
            return RENAME.get(bare, bare) + word[len(bare):]
        return " ".join(one(w) for w in text.split())
    return {**world, "group": tuple(RENAME[w] for w in world["group"]),
            "other": RENAME[world["other"]], "new": RENAME[world["new"]],
            "lines": tuple(swap(x) for x in world["lines"]),
            "kinds": tuple(swap(x) for x in world["kinds"]), "kind": RENAME[world["kind"]],
            "ask": swap(world["ask"]), "deny": swap(world["deny"])}


def _read(lines):
    return tuple(t for line in lines for t in read_thoughts(line, perspective="other"))


def lemma_of(thoughts, surface_stem):
    for t in thoughts:
        for d in t.dependencies:
            if d.argument.head.lemma.startswith(surface_stem[:3]):
                return d.argument.head.lemma
    return surface_stem


def checks(world):
    thoughts = _read(world["lines"])
    images = word_images(thoughts)
    new = lemma_of(thoughts, world["new"])
    group = [lemma_of(thoughts, w) for w in world["group"]]
    other = lemma_of(thoughts, world["other"])
    found = {}
    alike = alike_words(images.get(new, Counter()), images, exclude={new})
    ranked = sorted(alike, key=lambda w: -alike[w])
    found["группа"] = set(ranked[:3]) == set(group) and alike.get(other, 0) < min(
        alike.get(w, 0) for w in group)
    kinds = thought_kinds(_read(world["kinds"]))
    guess = image_guess(images.get(new, Counter()), images, kinds, exclude={new})
    found["вид"] = guess is not None and guess.kind == lemma_of(
        _read(world["kinds"][:1]), world["kind"]) or (
        guess is not None and guess.kind.startswith(world["kind"][:3]))
    concepts = [c for c in unnamed_concepts(images) if new in c.members]
    found["безымянное понятие"] = bool(concepts) and set(concepts[0].members) == {
        new, *group} and other not in concepts[0].members
    one = thought_kinds(_read(world["kinds"][:1]))
    named = image_guess(images.get(new, Counter()), images, one, exclude={new})
    found["название группы"] = named is not None and named.kind.startswith(world["kind"][:3])
    found["_concept"] = concepts[0].concept_id if concepts else None
    asked = next(t for t in read_thoughts(world["ask"], perspective="other"))
    moves = moves_on_records(asked, thoughts)
    expected = [t for kind, t in moves if kind in {"answer", "guess"} and not t.negated]
    found["свойство"] = bool(expected)
    found["объяснение"] = bool(expected) and any(
        e.startswith("answer_on:") or e == "guess" for e in expected[0].evidence)
    denied = _read((*world["lines"], world["deny"]))
    after = [t for kind, t in moves_on_records(asked, denied)
             if kind in {"answer", "guess"}]
    found["исключение"] = bool(expected) and bool(after) and all(t.negated for t in after)
    found["_guess"] = guess.kind if guess else None
    found["_alike"] = ranked[:4]
    return found


def plain_memory(world):
    """A memory that answers only what it was told: the baseline."""
    told = {" ".join(x.split()) for x in world["lines"]}
    return {"свойство": world["ask"].rstrip("?") in told}


def without_words(world):
    """Check 1 and 2 on concept numbers instead of words."""
    path = Path(__file__).with_name("concept_bench.py")
    spec = importlib.util.spec_from_file_location("concept_bench", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    thoughts = _read(world["lines"])
    kinds_t = _read(world["kinds"])
    bindings = bench.Bindings()
    mine, my_kinds = bench.to_concepts(thoughts, bindings), bench.to_concepts(kinds_t, bindings)
    new = bindings.concept(lemma_of(thoughts, world["new"]))

    def run(_):
        images = word_images(mine)
        guess = image_guess(images.get(new, Counter()), images, thought_kinds(my_kinds),
                            exclude={new})
        alike = alike_words(images.get(new, Counter()), images, exclude={new})
        asked = bench.to_concepts(read_thoughts(world["ask"], perspective="other")[0], bindings)
        carried = [t for kind, t in moves_on_records(asked, mine) if kind == "guess"]
        held = [c.members for c in unnamed_concepts(images) if new in c.members]
        return (guess.kind if guess else None,
                tuple(sorted(alike, key=lambda w: -alike[w])[:3]), bool(carried),
                held[0] if held else ())
    kind, alike, carried, members = bench._on_concepts(run, None, bindings)
    return (bindings.word.get(kind, kind), tuple(sorted(bindings.word.get(a, a)
                                                        for a in alike)), carried,
            tuple(sorted(bindings.word.get(m, m) for m in members)))


def main() -> int:
    first, second = checks(WORLD), checks(renamed(WORLD))
    names = [k for k in first if not k.startswith("_")]
    for name in names:
        mark = "да" if first[name] else "нет"
        same = "так же" if first[name] == second[name] else "ИНАЧЕ"
        print(f"{name}: {mark} (в других словах {same})")
    print(f"догадка о виде: {first['_guess']}; похожие: {first['_alike']}")
    print(f"простая память, свойство: {'да' if plain_memory(WORLD)['свойство'] else 'нет'}")
    kind, alike, carried, members = without_words(WORLD)
    plain_alike = tuple(sorted(first["_alike"][:3]))
    same = (kind == first["_guess"] and alike == plain_alike and carried == first["свойство"]
            and bool(members) == first["безымянное понятие"])
    print(f"без слов: вид {kind}, похожие {alike}, свойство {'да' if carried else 'нет'}, "
          f"понятие {members}; {'так же' if same else 'ИНАЧЕ'}")
    print(f"своё понятие: {first['_concept']}")
    print(f"итого: {sum(bool(first[n]) for n in names)} из {len(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
