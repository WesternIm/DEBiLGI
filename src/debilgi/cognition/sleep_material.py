"""The actual material a native replay can learn from, independent of its question.

A version is a content digest, not a wall-clock date or a changed path. Code is
fingerprinted once for this service lifetime; a new running build gets a new
version on restart. The small corpus of lessons and known books is checked for
changes at each unit using cached file metadata and their actual content hash.
No chat, exam, generated feedback list or private memory database is included.
"""

from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path
from threading import Lock


class SleepMaterial:
    def __init__(self):
        self._source = Path(__file__).resolve().parents[1]
        self._root = self._source.parents[1]
        self._code: str | None = None
        self._cached: dict[Path, tuple[tuple[int, int, int, int], str]] = {}
        self._lock = Lock()

    @staticmethod
    def _combine(files) -> str:
        digest = hashlib.sha256()
        for name, content in sorted(files):
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(content.encode("ascii"))
            digest.update(b"\0")
        return digest.hexdigest()

    def _file_digest(self, path: Path, *, unzip=False) -> str:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return "missing"
        signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._cached.get(path)
        if cached is not None and cached[0] == signature:
            return cached[1]
        digest = hashlib.sha256()
        # The generated shelf is a material projection. Ignore gzip timestamp
        # headers: the very same books read again are not new knowledge.
        opener = gzip.open if unzip else open
        with opener(path, "rb") as stream:
            for block in iter(lambda: stream.read(65536), b""):
                digest.update(block)
        found = digest.hexdigest()
        self._cached[path] = signature, found
        return found

    def revision(self) -> str:
        from debilgi.language import shelf, taught
        from debilgi.reckoning import asked

        with self._lock:
            if self._code is None:
                self._code = self._combine(
                    (str(p.relative_to(self._source)), self._file_digest(p))
                    for p in self._source.rglob("*.py")
                    if p.is_file()
                )
            material = [("running_package", self._code)]
            for directory in (self._root / "scripts/offline/lessons",
                              self._root / "books"):
                material.extend((str(p.relative_to(self._root)),
                                 self._file_digest(p))
                                for p in directory.rglob("*")
                                if p.is_file() and p.suffix in {
                                    ".txt", ".json", ".gz", ".npz", ".tsv"})
            # The common lesson loaders accept path overrides. Fingerprint
            # those exact file inputs, not every file in an external directory.
            for name, raw in os.environ.items():
                if name.startswith("DEBILGI_") and name.endswith("_LESSON") and raw.strip():
                    path = Path(raw).expanduser()
                    material.append((name, self._file_digest(path)))
            material.append(("reckoning_signs",
                             self._file_digest(asked.lesson_path().with_name("reckoning_signs.txt"))))
            known = taught.folder()
            material.extend((f"known/{p.name}", self._file_digest(p))
                            for p in known.glob("*.txt") if p.name != "clashes.txt")
            material.extend((f"known/books/{p.name}", self._file_digest(p))
                            for p in shelf.folder().glob("*.txt"))
            material.append(("known/books/parsed_shelf",
                             self._file_digest(shelf.folder() / shelf.SHELF, unzip=True)))
            # A switched-off skill is not the same available repertoire.
            # Only public feature switches are considered, never credentials.
            for name, value in os.environ.items():
                if name.startswith(("DEBILGI_THOUGHT", "DEBILGI_NIGHT_")) or name in {
                    "DEBILGI_TEMPORAL_COORDINATE", "DEBILGI_TIMEZONE",
                    "DEBILGI_THINKING", "DEBILGI_THINK_SECONDS",
                }:
                    material.append((name, hashlib.sha256(value.encode()).hexdigest()))
            return self._combine(material)
