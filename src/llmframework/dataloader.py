"""Deterministic data order with exact resume.

Spec: ``docs/SPEC.md`` §7 (invariants D1–D6, F4).

A batch is a pure function of ``(manifest id, seed, step, rank, world size, batch size)``.
The loader holds no hidden cursor, so "resume" is just "ask for the next step", and the
saved state is a few integers.
"""

from __future__ import annotations

from typing import Any, Mapping

from llmframework.manifest import LicensePolicy, Manifest

# A record address: (shard sha256, record index within the shard).
Address = tuple[str, int]


class DeterministicLoader:
    def __init__(
        self,
        manifest: Manifest,
        *,
        seed: int,
        batch_size: int,  # per rank
        world_size: int = 1,
        policy: LicensePolicy | None = None,  # None: every non-quarantined shard
    ):
        """Raises ``ManifestError(codes=["no_data"])`` if filtering leaves nothing to load."""
        raise NotImplementedError

    @property
    def records(self) -> int:
        """Records available after licence and quarantine filtering."""
        raise NotImplementedError

    @property
    def steps_per_epoch(self) -> int:
        raise NotImplementedError

    def batch(self, step: int, rank: int = 0) -> tuple[Address, ...]:
        """The record addresses for ``step`` on ``rank``."""
        raise NotImplementedError

    def state(self, step: int) -> dict[str, Any]:
        """JSON-serialisable state from which ``resume`` continues at ``step``."""
        raise NotImplementedError

    @classmethod
    def resume(
        cls,
        state: Mapping[str, Any],
        manifest: Manifest,
        *,
        batch_size: int | None = None,
        policy: LicensePolicy | None = None,
    ) -> "DeterministicLoader":
        """Rebuild the loader a state came from.

        Raises ``ResumeError`` with ``manifest_mismatch`` or ``batch_size_mismatch`` (D4).
        The step to continue from is ``state["step"]``.
        """
        raise NotImplementedError
