"""Learn how people write and use words from a file of their lines, and look at what was learned.

Run: PYTHONPATH=src python scripts/offline/forms_book.py LINES.json OUT.json.gz [--workers 4]
LINES.json is a list of lines (one message each). Put OUT as ``book.forms.json.gz`` beside the
other learned files (``DEBILGI_DISTRIBUTIONAL_DIR``, by default ``data/distributional``), and
``book.company.npz``, written next to it, there too: by it the book grows from what is said on a
server (``DEBILGI_THOUGHT_GROW``).
"""

import argparse
import json
from pathlib import Path

from debilgi.language.heard_forms import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lines", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    given = parser.parse_args()
    book = build(json.loads(given.lines.read_text(encoding="utf-8")), workers=given.workers,
                 told=lambda turn: print("round", turn + 1, flush=True),
                 keep=given.out.with_name("book.company.npz"))
    book.save(given.out)
    print(f"{book.lines} lines, {len(book.written_for)} forms written for another word, "
          f"{len(book.small)} small words, {len(book.odd)} words no dictionary has, "
          f"{given.out.stat().st_size // 1024} KB")
    print(" ".join(f"{a}→{b}" for a, b in sorted(book.written_for.items())))
    print(" ".join(sorted(book.small)))
