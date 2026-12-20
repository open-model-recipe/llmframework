"""Raw files (PDF, HTML, JSON, JSONL, text, Markdown) → canonical shards + manifest.

Spec: ``docs/SPEC.md`` §5 (invariants I1–I8).

Canonical record, one JSON object per line, keys sorted::

    {"id": "<sha256>", "text": "...",
     "source": {"path": "...", "sha256": "...", "license": "...",
                "extractor": "html", "extractor_version": "1"}}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from llmframework.manifest import Manifest


@dataclass(frozen=True)
class Source:
    path: Path
    license: str | None = None  # None → the shard is quarantined as ``unknown_license`` (I6)
    mapping: Mapping[str, str] | None = None  # JSON only: canonical field → field in the file


@dataclass(frozen=True)
class Rejection:
    source: str  # path of the input file
    locator: str | None  # e.g. "line 2"; None when the whole file was rejected
    reason: str  # "malformed_json" | "missing_mapping" | "needs_ocr" | "unsupported_format" | "empty"


@dataclass(frozen=True)
class IngestReport:
    manifest: Manifest
    discovered: int  # input files seen
    converted: int  # input files that produced at least one record
    records: int
    rejections: tuple[Rejection, ...]


def convert(sources: Sequence[Source], out_dir: Path) -> IngestReport:
    """Extract, normalise and shard ``sources`` into ``out_dir``.

    Deterministic (I2), accounts for every input (I1), and never mixes licences in a shard.
    """
    raise NotImplementedError


def read_records(manifest: Manifest, root: Path) -> Iterator[dict]:
    """Yield the canonical records of every shard listed in ``manifest``, in manifest order."""
    raise NotImplementedError
