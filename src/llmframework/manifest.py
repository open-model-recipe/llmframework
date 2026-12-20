"""Immutable, content-addressed data manifests and licence-based shard selection.

Spec: ``docs/SPEC.md`` §6 (invariants M1–M6, F1–F3).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from llmframework.errors import ManifestError, TamperError
from llmframework.licenses import UNKNOWN_LICENSE, canonical_license

SPEC_VERSION = 1
QUARANTINE_UNKNOWN_LICENSE = "unknown_license"


def canonical_json(value: Any) -> str:
    """The one JSON form that hashes are computed over: sorted keys, no whitespace."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _posix(path: str) -> str:
    """Manifest paths are POSIX and NFC-normalised so the id is the same on every OS."""
    return unicodedata.normalize("NFC", PurePosixPath(str(path).replace("\\", "/")).as_posix())


@dataclass(frozen=True)
class Shard:
    path: str  # POSIX path relative to the manifest root
    sha256: str  # of the file bytes as stored
    bytes: int
    records: int
    license: str  # SPDX identifier, ``LicenseRef-*``, or UNKNOWN (which forces quarantine)
    quarantine: str | None = None  # reason code; a quarantined shard is never loaded
    lineage: Mapping[str, Any] = field(default_factory=dict)  # sources, extractor or generator locks

    def __hash__(self) -> int:  # lineage is a mapping, so hash the identifying fields only
        return hash((self.path, self.sha256, self.bytes, self.records, self.license, self.quarantine))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "records": self.records,
            "license": self.license,
            "quarantine": self.quarantine,
            "lineage": dict(self.lineage),
        }

    @property
    def loadable(self) -> bool:
        """Whether this shard may ever be read for training (F1)."""
        return self.quarantine is None and self.license != UNKNOWN_LICENSE


@dataclass(frozen=True)
class Manifest:
    shards: tuple[Shard, ...]
    parent: str | None = None  # id of the manifest this one was derived from

    def _body(self) -> dict[str, Any]:
        ordered = sorted(self.shards, key=lambda s: (s.sha256, s.path))
        return {"spec": SPEC_VERSION, "parent": self.parent, "shards": [s.to_dict() for s in ordered]}

    @property
    def id(self) -> str:
        """SHA-256 of the canonical JSON form; independent of shard listing order (M1)."""
        return sha256_bytes(canonical_json(self._body()).encode("utf-8"))


def build_manifest(root: Path, entries: Sequence[Mapping[str, Any]], parent: str | None = None) -> Manifest:
    """Hash the files named by ``entries`` (``path``, ``license``, optional ``quarantine`` and
    ``lineage``) under ``root``.

    Raises ``ManifestError(codes=["missing_license"])`` if an entry has no licence (M6) and
    ``invalid_license`` if it is not a licence identifier (M7). An entry whose licence is
    ``UNKNOWN`` is quarantined as ``unknown_license``.
    """
    root = Path(root)
    problems: list[tuple[str, str]] = []
    shards: dict[str, Shard] = {}
    for entry in entries:
        if not entry.get("path"):
            problems.append(("missing_path", "an entry has no path"))
            continue
        path = _posix(entry["path"])
        license_id = entry.get("license")
        if not isinstance(license_id, str) or not license_id.strip():
            problems.append(("missing_license", f"{path}: no licence given"))
            continue
        try:
            license_id = canonical_license(license_id, allow_unknown=True)
        except ManifestError as error:
            problems.append(("invalid_license", f"{path}: {error}"))
            continue
        if path in shards:
            problems.append(("duplicate_shard", f"{path}: listed more than once"))
            continue
        file = root / path
        if not file.is_file():
            problems.append(("shard_missing", f"{path}: file not found"))
            continue
        data = file.read_bytes()
        quarantine = entry.get("quarantine")
        if license_id == UNKNOWN_LICENSE and not quarantine:
            quarantine = QUARANTINE_UNKNOWN_LICENSE
        shards[path] = Shard(
            path=path,
            sha256=sha256_bytes(data),
            bytes=len(data),
            records=sum(1 for line in data.splitlines() if line.strip()),
            license=license_id,
            quarantine=quarantine,
            lineage=dict(entry.get("lineage") or {}),
        )
    if problems:
        raise ManifestError("; ".join(m for _, m in problems), codes=dict.fromkeys(c for c, _ in problems))
    return Manifest(shards=tuple(shards[path] for path in sorted(shards)), parent=parent)


def save_manifest(manifest: Manifest, path: Path) -> None:
    """Write the manifest, including its id, as canonical JSON."""
    document = {"id": manifest.id, **manifest._body()}
    Path(path).write_text(json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8", newline="\n")  # fmt: skip


def load_manifest(path: Path) -> Manifest:
    """Read a manifest. Raises ``TamperError(codes=["manifest_modified"])`` if the stored
    id does not match the content (M4)."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        manifest = Manifest(
            shards=tuple(Shard(**shard) for shard in document["shards"]),
            parent=document.get("parent"),
        )
        stored_id, spec = document["id"], document.get("spec")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ManifestError(f"{path}: not a readable manifest ({exc})", codes=["manifest_malformed"]) from exc
    if spec != SPEC_VERSION:
        raise ManifestError(f"{path}: unsupported manifest spec {spec!r}", codes=["unsupported_spec"])
    if manifest.id != stored_id:
        raise TamperError(
            f"{path}: content does not match its recorded id {stored_id[:12]}… (now {manifest.id[:12]}…)",
            codes=["manifest_modified"],
        )
    return manifest


def verify_manifest(manifest: Manifest, root: Path) -> None:
    """Recompute every shard hash under ``root``.

    Raises ``TamperError`` with ``shard_modified`` (M2) or ``shard_missing`` (M3); the
    message names the shard path.
    """
    root = Path(root)
    problems: list[tuple[str, str]] = []
    for shard in sorted(manifest.shards, key=lambda s: s.path):
        file = root / shard.path
        if not file.is_file():
            problems.append(("shard_missing", f"{shard.path}: missing"))
        elif file.stat().st_size != shard.bytes or sha256_file(file) != shard.sha256:
            problems.append(("shard_modified", f"{shard.path}: content does not match its recorded hash"))
    if problems:
        raise TamperError("; ".join(m for _, m in problems), codes=dict.fromkeys(c for c, _ in problems))


def quarantine_shard(manifest: Manifest, path: str, reason: str) -> Manifest:
    """A *new* manifest with ``path`` quarantined and ``parent`` set to the old id (M5)."""
    path = _posix(path)
    if path not in {s.path for s in manifest.shards}:
        raise ManifestError(f"{path}: not in this manifest", codes=["unknown_shard"])
    if not reason:
        raise ManifestError("a quarantine needs a reason", codes=["missing_reason"])
    shards = tuple(dataclasses.replace(s, quarantine=reason) if s.path == path else s for s in manifest.shards)
    return Manifest(shards=shards, parent=manifest.id)


@dataclass(frozen=True)
class LicensePolicy:
    """The licences a recipe may train on. Identifiers are checked and stored in canonical
    form (M7): a misspelt entry is an error, not an allow-list that silently matches nothing."""

    allowed: frozenset[str]

    def __post_init__(self) -> None:
        canonical = frozenset(canonical_license(entry, allow_unknown=True) for entry in self.allowed)
        object.__setattr__(self, "allowed", canonical)


@dataclass(frozen=True)
class Selection:
    included: tuple[Shard, ...]
    excluded: tuple[tuple[Shard, str], ...]  # (shard, reason): "quarantined" | "license_not_allowed"


def select_shards(manifest: Manifest, policy: LicensePolicy | None) -> Selection:
    """Split shards into those a recipe may train on and those it may not (F1–F3).

    ``policy=None`` applies no licence allow-list, but quarantine still excludes.
    """
    included, excluded = [], []
    for shard in sorted(manifest.shards, key=lambda s: s.path):
        if not shard.loadable:
            excluded.append((shard, "quarantined"))
        elif policy is not None and shard.license not in policy.allowed:
            excluded.append((shard, "license_not_allowed"))
        else:
            included.append(shard)
    return Selection(tuple(included), tuple(excluded))
