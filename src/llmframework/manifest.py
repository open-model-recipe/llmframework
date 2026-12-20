"""Immutable, content-addressed data manifests and licence-based shard selection.

Spec: ``docs/SPEC.md`` §6 (invariants M1–M6, F1–F3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

UNKNOWN_LICENSE = "UNKNOWN"
QUARANTINE_UNKNOWN_LICENSE = "unknown_license"


@dataclass(frozen=True)
class Shard:
    path: str  # POSIX path relative to the manifest root
    sha256: str  # of the file bytes as stored
    bytes: int
    records: int
    license: str  # SPDX identifier, ``LicenseRef-*``, or UNKNOWN (which forces quarantine)
    quarantine: str | None = None  # reason code; a quarantined shard is never loaded
    lineage: Mapping[str, Any] = field(default_factory=dict)  # sources, extractor or generator locks


@dataclass(frozen=True)
class Manifest:
    shards: tuple[Shard, ...]
    parent: str | None = None  # id of the manifest this one was derived from

    @property
    def id(self) -> str:
        """SHA-256 of the canonical JSON form; independent of shard listing order (M1)."""
        raise NotImplementedError


def build_manifest(root: Path, entries: Sequence[Mapping[str, Any]], parent: str | None = None) -> Manifest:
    """Hash the files named by ``entries`` (``path``, ``license``, optional ``quarantine`` and
    ``lineage``) under ``root``.

    Raises ``ManifestError(codes=["missing_license"])`` if an entry has no licence (M6). An
    entry whose licence is ``UNKNOWN`` is quarantined as ``unknown_license``.
    """
    raise NotImplementedError


def save_manifest(manifest: Manifest, path: Path) -> None:
    """Write the manifest, including its id, as canonical JSON."""
    raise NotImplementedError


def load_manifest(path: Path) -> Manifest:
    """Read a manifest. Raises ``TamperError(codes=["manifest_modified"])`` if the stored
    id does not match the content (M4)."""
    raise NotImplementedError


def verify_manifest(manifest: Manifest, root: Path) -> None:
    """Recompute every shard hash under ``root``.

    Raises ``TamperError`` with ``shard_modified`` (M2) or ``shard_missing`` (M3); the
    message names the shard path.
    """
    raise NotImplementedError


def quarantine_shard(manifest: Manifest, path: str, reason: str) -> Manifest:
    """A *new* manifest with ``path`` quarantined and ``parent`` set to the old id (M5)."""
    raise NotImplementedError


@dataclass(frozen=True)
class LicensePolicy:
    allowed: frozenset[str]


@dataclass(frozen=True)
class Selection:
    included: tuple[Shard, ...]
    excluded: tuple[tuple[Shard, str], ...]  # (shard, reason): "quarantined" | "license_not_allowed"


def select_shards(manifest: Manifest, policy: LicensePolicy) -> Selection:
    """Split shards into those a recipe may train on and those it may not (F1–F3)."""
    raise NotImplementedError
