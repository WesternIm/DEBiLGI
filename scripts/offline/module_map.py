"""The map of the bot: what each part is for, who calls it, whom it calls, behind which flag.

    python scripts/offline/module_map.py > MAP.md

Made from the code itself (first words of each module, its imports, the flags it asks for), so it
is not to be kept up by hand.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
ROOT = SRC / "debilgi"


def _name(path: Path) -> str:
    return ".".join(path.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")


def main() -> None:
    paths = {_name(p): p for p in sorted(ROOT.rglob("*.py"))}
    text = {m: p.read_text(encoding="utf-8") for m, p in paths.items()}
    calls: dict[str, set[str]] = defaultdict(set)
    about: dict[str, str] = {}
    for module, source in text.items():
        tree = ast.parse(source)
        first = (ast.get_docstring(tree) or "").split("\n\n")[0].replace("\n", " ")
        about[module] = re.split(r"(?<=[.!?])\s", first)[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for name in (node.module, *(f"{node.module}.{a.name}" for a in node.names)):
                    if name in paths and name != module:
                        calls[module].add(name)
            elif isinstance(node, ast.Import):
                calls[module] |= {a.name for a in node.names if a.name in paths} - {module}
    # (a package named for one of its modules is no caller of its own)
    called: dict[str, set[str]] = defaultdict(set)
    for module, others in calls.items():
        for other in others:
            called[other].add(module)
    flags = {m: sorted(set(re.findall(r"thought_(\w+)_enabled", s))) for m, s in text.items()}

    def short(module: str) -> str:
        return module.removeprefix("debilgi.")

    print("# Map of the bot\n\nMade by `scripts/offline/module_map.py`, not by hand.\n")
    groups: dict[str, list[str]] = defaultdict(list)
    for module in paths:
        parts = module.split(".")
        groups[parts[1] if len(parts) > 2 else "(top)"].append(module)
    for group, modules in sorted(groups.items(), key=lambda g: -sum(
            text[m].count("\n") for m in g[1])):
        print(f"\n## {group}: {len(modules)} modules, "
              f"{sum(text[m].count(chr(10)) for m in modules)} lines\n")
        print("| part | lines | what it is for | called by | flags |\n|---|---|---|---|---|")
        for module in sorted(modules, key=lambda m: -text[m].count("\n")):
            if text[module].count(chr(10)) < 10:  # (the first line of a package, no part)
                continue
            by = sorted(short(m).rpartition(".")[2] for m in called[module])
            who = ", ".join(by[:4]) + (f" and {len(by) - 4} more" if len(by) > 4 else "")
            print(f"| {short(module)} | {text[module].count(chr(10))} | "
                  f"{about[module].replace('|', '/') or '?'} | {who or '**nobody**'} | "
                  f"{', '.join(flags[module][:4])} |")


if __name__ == "__main__":
    main()
