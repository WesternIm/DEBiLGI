"""One mark for what every script writes in its own way: «？», «؟» and «?» all ask.

Nothing is listed here: what a mark is, its own name in Unicode says («FULLWIDTH QUESTION MARK»,
«ARABIC COMMA»).  Letters, digits and small raised signs are left as they are: «x²» is not «x2».
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_KINDS = {"QUESTION MARK": "?", "EXCLAMATION MARK": "!", "SEMICOLON": ";", "COLON": ":",
          "COMMA": ",", "FULL STOP": "."}
_OTHER = re.compile(r"[^\w\s\x00-\x7f]")


@lru_cache(maxsize=512)
def _same(mark: str) -> str:
    kind = unicodedata.category(mark)
    if kind[0] not in "PS":
        return mark
    name = unicodedata.name(mark, "")
    if kind == "Po" and "INVERTED" not in name and "DOUBLE" not in name:
        for ending, plain in _KINDS.items():
            if name.endswith(ending):
                return plain
    # a wide or narrow writing of a plain sign: «（», «＋», «＝»
    wide = unicodedata.decomposition(mark).startswith(("<wide>", "<narrow>", "<small>"))
    plain = unicodedata.normalize("NFKC", mark)
    return plain if wide and len(plain) == 1 and plain.isascii() else mark


def same_marks(text: str) -> str:
    return _OTHER.sub(lambda found: _same(found[0]), text)
