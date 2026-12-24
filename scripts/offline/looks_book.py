"""python looks_book.py out.json font.ttf …

Which signs look like which letters. Nobody lists them: each letter and each sign is drawn in a few
fonts, small and capital, and those whose drawings nearly cover one another look alike. For a bot
with no eyes this is what the eyes would say. (Needs Pillow; run once, the book is kept.)
"""

from __future__ import annotations

import json
import sys

from PIL import Image, ImageDraw, ImageFont

_LETTERS = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєғқңөұүһә"
_SIGNS = ("abcdefghijklmnopqrstuvwxyz0123456789@#$&€£¥|!+<>[]{}/\\"
          "αβγδεηθικλμνοπρστυφχψωłøßæœđħ")
_SIZE, _GRID = 96, 24
LIKE = 0.62  # so much of two drawings must be in both


def _dots(page) -> list[int]:
    return [1 if p > 90 else 0 for p in page.resize((_GRID * 2, _GRID * 2)).tobytes()]


def _drawn(sign: str, font) -> tuple[list[int], list[int]] | None:
    """The sign as it stands on its line, where how high it is counts too, and by its shape."""
    page = Image.new("L", (_SIZE * 2, _SIZE * 2), 0)
    ImageDraw.Draw(page).text((_SIZE // 2, _SIZE // 4), sign, font=font, fill=255)
    box = page.getbbox()
    if box is None:
        return None
    wide = box[2] - box[0]
    # (the line it stands on is the same for all; to the side it is moved to the middle)
    top = _SIZE // 4
    frame = page.crop((box[0] - (_SIZE - wide) // 2, top,
                       box[0] - (_SIZE - wide) // 2 + _SIZE, top + int(_SIZE * 1.25)))
    return _dots(frame), _dots(page.crop(box))


def _alike(ones, others) -> float:
    return max(_covers(a, b) for a, b in zip(ones, others, strict=True))


def _covers(one: list[int], other: list[int]) -> float:
    both = sum(a & b for a, b in zip(one, other, strict=True))
    any_ = sum(a | b for a, b in zip(one, other, strict=True))
    return both / any_ if any_ else 0.0


def main() -> None:
    target, *fonts = sys.argv[1:]
    found: dict[str, dict[str, float]] = {}
    for path in fonts:
        font = ImageFont.truetype(path, _SIZE)
        letters = {(ch, form): _drawn(form, font) for ch in _LETTERS
                   for form in {ch, ch.upper()}}
        for sign in _SIGNS:
            for form in {sign, sign.upper()}:
                if len(form) != 1 or (seen := _drawn(form, font)) is None:
                    continue
                for (ch, _), drawn in letters.items():
                    if drawn is not None:
                        like = _alike(seen, drawn)
                        kept = found.setdefault(form, {})
                        kept[ch] = max(kept.get(ch, 0.0), round(like, 2))
    book = {sign: dict(sorted(((ch, n) for ch, n in of.items() if n >= LIKE),
                              key=lambda one: -one[1])[:5]) for sign, of in found.items()}
    with open(target, "w", encoding="utf-8") as f:
        json.dump({s: of for s, of in sorted(book.items()) if of}, f, ensure_ascii=False,
                  separators=(",", ":"))


if __name__ == "__main__":
    main()
