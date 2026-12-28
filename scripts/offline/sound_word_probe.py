"""Additional post-freeze evaluator: unseen complete word, known lexical stem.

The learner receives only raw strings. The external evaluator withholds one
branch of a feature shift and checks whole-word predictions cold and warm.
"""

import json
import random
import statistics
import tracemalloc
from dataclasses import asdict
from time import perf_counter_ns

from sound_bench import MODES, build, strong_artificial

# Fresh, fixed independently of the primary final generator seeds.
SEEDS = (5021, 5039, 5051)


def trial(seed, mode):
    floor, groups, pairs = strong_artificial(seed, mode)
    hold = seed % len(pairs)
    rng = random.Random(seed + 101)
    lines = []
    roots = list(groups[1])
    for side, group in enumerate(groups):
        for root in group:
            lines.append(f"base {root} base")
            for j, pair in enumerate(pairs):
                if (side, j) != (1, hold):
                    cue = f"mark{chr(97 + j)}"
                    lines.append(f"{cue} {root}{pair[side]} {cue}")
    rng.shuffle(lines)
    tracemalloc.start()
    model = build(floor, lines)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    counts = dict(
        n=0,
        root_correct=0,
        lemma_correct=0,
        same=0,
        cold_checks=0,
        warm_checks=0,
        cold_time_ns=[],
        warm_time_ns=[],
        peak_bytes=peak,
        formulas=len(model.formulas),
    )
    target = pairs[hold][1]
    for root in roots:
        word = root + target
        if word in model.seen:
            continue
        counts["n"] += 1
        tick = perf_counter_ns()
        cold = model.analyze(word, reuse=False)
        counts["cold_time_ns"].append(perf_counter_ns() - tick)
        tick = perf_counter_ns()
        warm = model.analyze(word, reuse=True)
        counts["warm_time_ns"].append(perf_counter_ns() - tick)
        counts["root_correct"] += root == warm.root
        counts["lemma_correct"] += root == warm.lemma
        counts["same"] += {k: v for k, v in asdict(cold).items() if k != "checks"} == {
            k: v for k, v in asdict(warm).items() if k != "checks"
        }
        counts["cold_checks"] += cold.checks
        counts["warm_checks"] += warm.checks
    for key in ("cold_time_ns", "warm_time_ns"):
        counts[key] = int(statistics.median(counts[key])) if counts[key] else None
    return counts


if __name__ == "__main__":
    print(json.dumps({m: [trial(s, m) for s in SEEDS] for m in MODES}, indent=2))
