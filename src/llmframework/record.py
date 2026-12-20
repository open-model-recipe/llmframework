"""The run record: an append-only, hash-chained log of what a run did.

Spec: ``docs/SPEC.md`` §8 (invariants A1–A3).

One JSON object per line. Each entry carries its position and the SHA-256 of the line
before it, so changing, removing or reordering an earlier entry breaks the chain. What a
chain cannot show is that entries were cut off the *end*: keep the id of the last entry
(``RunRecord.head``) somewhere else if that matters.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from llmframework.errors import TamperError
from llmframework.manifest import canonical_json

SPEC_VERSION = 1
_RESERVED = frozenset({"seq", "prev", "kind"})


def _digest(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def read_record(path: Path) -> list[dict[str, Any]]:
    """The entries of a run record, after checking the chain.

    Raises ``TamperError(codes=["record_modified"])`` if an entry was changed, removed,
    reordered or is not valid JSON (A1).
    """
    entries: list[dict[str, Any]] = []
    previous = ""
    with open(path, "rb") as lines:
        for number, line in enumerate(lines):
            body = line.rstrip(b"\r\n")
            try:
                entry = json.loads(body)
                intact = entry["seq"] == number and entry["prev"] == previous
            except (ValueError, KeyError, TypeError):
                intact = False
            if not intact:
                raise TamperError(f"{path}: entry {number} does not follow from the one before it",
                                  codes=["record_modified"])  # fmt: skip
            entries.append(entry)
            previous = _digest(body)
    return entries


class RunRecord:
    """Appends entries to a run record. Opening an existing record verifies it first."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._count = 0
        self.head = ""  # SHA-256 of the last line written
        if self.path.exists():
            entries = read_record(self.path)
            self._count = len(entries)
            if entries:
                with open(self.path, "rb") as lines:
                    self.head = _digest(lines.read().splitlines()[-1])
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()

    def append(self, kind: str, **data: Any) -> Mapping[str, Any]:
        clash = _RESERVED & data.keys()
        if clash:
            raise ValueError(f"reserved field in a record entry: {', '.join(sorted(clash))}")
        entry = {"seq": self._count, "prev": self.head, "kind": kind, **data}
        line = canonical_json(entry).encode("utf-8")
        with open(self.path, "ab") as out:
            out.write(line + b"\n")
        self._count += 1
        self.head = _digest(line)
        return entry
