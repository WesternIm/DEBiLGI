"""Synthetic safety controls for the offline tool. No parser, user data or dictionaries.

A change is intentionally invisible until a single new observation. A second
feature and a different ending check that unrelated evidence survives.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from random import Random
from string import ascii_lowercase

from debilgi.language.adaptive_morphology import MorphTool, Observation


def controls(seed=7103, worlds=48, probes=24):
    random = Random(seed)
    totals = defaultdict(lambda: Counter(exact=0, idk=0, lies=0))
    rejected = stale = 0

    def check(name, answer, gold):
        totals[name]["idk" if answer is None else "exact" if answer == gold else "lies"] += 1

    for world in range(worlds):
        a, b, c, d, x, y, z = random.sample(ascii_lowercase, 7)
        one, two = (("slot", a),), (("slot", b),)

        # Distinct ending families with many unseen roots per family.
        def root(i, end):
            return f"{i}{end * 3}"

        def external(s, f, tags, world=world):
            return Observation(f"{world}/{s}/{f}", s, f, tags, "corpus")

        rows = [
            external(root(i, end), root(i, end) + ending, tags)
            for i in range(4)
            for end, ending, tags in ((c, x, one), (d, x, one), (d, z, two))
        ]
        tool = MorphTool(str(world))
        tool.observe(rows)
        exception = MorphTool(str(world))
        special = root(4, c)
        exception.observe([*rows, external(special, special + y, one)])
        check("literal_exception", exception.inverse(special, one).choice("form"), special + y)
        ambiguous = MorphTool(str(world))
        ambiguous.observe(
            [external(root(i, c), root(i, a), one) for i in range(probes)]
            + [external(root(i, d), root(i, a), two) for i in range(probes)]
        )

        for i in range(5, 5 + probes):
            s, t = root(i, c), root(i, d)
            check("retained_family", exception.inverse(t, one).choice("form"), t + x)
            check("before_feedback", tool.inverse(s, one).choice("form"), s + y)
            result = ambiguous.forward(root(i - 5, a))
            if {r.stem for r in result.alternatives} != {root(i - 5, c), root(i - 5, d)}:
                raise RuntimeError("lost an observed homonym")
            check("homonym", result.choice(), None)
            prediction = tool.inverse(s, one).alternatives[0]
            try:
                tool.observe([replace(external(s, prediction.form, one), origin="self")])
            except ValueError:
                rejected += 1
        old = tool.inverse(special, one).alternatives[0]
        tool.observe([replace(external(special, special + y, one), origin="correction")])
        stale += int(tool.read_chain(old) is not None)
        for i in range(5, 5 + probes):
            s, t = root(i, c), root(i, d)
            check("after_feedback", tool.inverse(s, one).choice("form"), s + y)
            check("other_feature", tool.inverse(t, two).choice("form"), t + z)
    return dict(
        seed=seed,
        worlds=worlds,
        probes=probes,
        results=dict(totals),
        self_rejected=rejected,
        stale_executions=stale,
    )


if __name__ == "__main__":
    print(json.dumps(controls(), indent=2))
