r"""Learn what two signs of a piece say together, beyond each alone (``heard_together``).

    python scripts/offline/learnt/both.py READER.json.gz OUT.json.gz TAUGHT.json [...]

The marks the book already gives stay as they are; pairs of signs from different ones (readers,
ties, the look of the piece) learn only what those marks still get wrong. Half of what they come to
is kept: they are many, and each was seen seldom.
"""

import sys

from whole_piece import looked, marked, teach

from debilgi.language import learnt_reader
from debilgi.language.whole_piece import _BEHIND, heard_together

KEPT, LEAST = 0.5, 0.01


def among_the_best(book, some):
    for rays, right in some:
        marks = marked(book.whole, rays)
        best = [i for i, m in enumerate(marks) if m > max(marks) - _BEHIND]
        right = [right[i] for i in best]
        if any(right) and not all(right):
            yield [{"mark": marks[i], **dict.fromkeys(heard_together(rays[i]), 1.0)}
                   for i in best], right


def main():
    reader, out, *taught = sys.argv[1:]
    book = learnt_reader._read(reader)
    some = list(among_the_best(book, (one for path in taught for one in looked(book, path))))
    worth = teach(some)
    book.both = {name: round(KEPT * w, 3) for name, w in worth.items()
                 if name != "mark" and abs(KEPT * w) >= LEAST}
    book.write(out)
    print(len(some), "questions,", len(book.both), "pairs")


if __name__ == "__main__":
    main()
