"""Deterministic data order with exact resume.

Spec: ``docs/SPEC.md`` §7 (invariants D1–D6, F4).

A batch is a pure function of ``(data, seed, step, rank, world size, batch size)``. The
loader holds no cursor, so "resume" is just "ask for the next step", and the saved state is
a few integers.

The shuffle is a keyed pseudo-random *permutation* of record indices (a small Feistel
network with cycle-walking), not a shuffled list. It needs no memory proportional to the
dataset, gives every record exactly once per epoch by construction, and depends only on
SHA-family hashes, so the order is identical on every platform and Python version.
"""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from typing import Any, Mapping

from llmframework.errors import ManifestError, ResumeError
from llmframework.manifest import LicensePolicy, Manifest, canonical_json, select_shards

# A record address: (shard sha256, record index within the shard).
Address = tuple[str, int]

_ROUNDS = 6


class _Permutation:
    """A bijection on ``range(n)`` determined by ``key``."""

    def __init__(self, n: int, key: bytes):
        self.n = n
        self.half_bits = max(1, math.ceil(max(1, (n - 1).bit_length()) / 2))
        self.mask = (1 << self.half_bits) - 1
        self.key = key

    def _round(self, index: int, value: int) -> int:
        digest = hashlib.blake2b(value.to_bytes(8, "big"), key=self.key, salt=bytes([index]), digest_size=8)
        return int.from_bytes(digest.digest(), "big") & self.mask

    def __call__(self, i: int) -> int:
        while True:  # cycle-walk: the Feistel domain is a power of four, at most 4n wide
            left, right = i >> self.half_bits, i & self.mask
            for index in range(_ROUNDS):
                left, right = right, left ^ self._round(index, right)
            i = (left << self.half_bits) | right
            if i < self.n:
                return i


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
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if batch_size < 1 or world_size < 1:
            raise ValueError("batch_size and world_size must be at least 1")
        # Canonical shard order is by content hash, so it cannot depend on listing order (D5).
        shards = sorted(select_shards(manifest, policy).included, key=lambda s: (s.sha256, s.path))
        shards = [s for s in shards if s.records > 0]
        if not shards:
            raise ManifestError("no usable records after licence and quarantine filtering", codes=["no_data"])

        self.manifest_id = manifest.id
        self.seed, self.batch_size, self.world_size = seed, batch_size, world_size
        self._licenses = None if policy is None else sorted(policy.allowed)
        self._shas = [s.sha256 for s in shards]
        self._starts = [0]
        for shard in shards:
            self._starts.append(self._starts[-1] + shard.records)
        self._records = self._starts[-1]
        # Identity of exactly what is being iterated: selected shards and their sizes.
        self.data_id = hashlib.sha256(canonical_json([[s.sha256, s.records] for s in shards]).encode()).hexdigest()
        self._epochs: dict[int, _Permutation] = {}

    @property
    def records(self) -> int:
        """Records available after licence and quarantine filtering."""
        return self._records

    @property
    def global_batch_size(self) -> int:
        return self.batch_size * self.world_size

    @property
    def steps_per_epoch(self) -> int:
        return math.ceil(self._records / self.global_batch_size)

    def _permutation(self, epoch: int) -> _Permutation:
        if epoch not in self._epochs:
            if len(self._epochs) > 8:
                self._epochs.clear()
            key = hashlib.sha256(f"{self.data_id}:{self.seed}:{epoch}".encode()).digest()
            self._epochs[epoch] = _Permutation(self._records, key)
        return self._epochs[epoch]

    def _address(self, position: int) -> Address:
        """The record at ``position`` of the endless stream of reshuffled epochs."""
        epoch, offset = divmod(position, self._records)
        index = self._permutation(epoch)(offset)
        shard = bisect_right(self._starts, index) - 1
        return self._shas[shard], index - self._starts[shard]

    def batch(self, step: int, rank: int = 0) -> tuple[Address, ...]:
        """The record addresses for ``step`` on ``rank``."""
        if step < 0 or not 0 <= rank < self.world_size:
            raise ValueError(f"step must be >= 0 and rank in [0, {self.world_size})")
        first = step * self.global_batch_size + rank * self.batch_size
        return tuple(self._address(first + i) for i in range(self.batch_size))

    def state(self, step: int) -> dict[str, Any]:
        """JSON-serialisable state from which ``resume`` continues at ``step``."""
        return {
            "spec": 1,
            "step": step,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "world_size": self.world_size,
            "manifest_id": self.manifest_id,
            "data_id": self.data_id,
            "licenses": self._licenses,
        }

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

        Raises ``ResumeError`` with ``manifest_mismatch``, ``batch_size_mismatch`` or
        ``selection_mismatch`` (D4). The step to continue from is ``state["step"]``.
        """
        problems = []
        if manifest.id != state.get("manifest_id"):
            problems.append("manifest_mismatch")
        if batch_size is not None and batch_size != state.get("batch_size"):
            problems.append("batch_size_mismatch")
        if problems:
            raise ResumeError(f"saved loader state does not match this run: {', '.join(problems)}", codes=problems)
        if policy is None and state.get("licenses") is not None:
            policy = LicensePolicy(frozenset(state["licenses"]))
        loader = cls(manifest, seed=state["seed"], batch_size=state["batch_size"],
                     world_size=state["world_size"], policy=policy)  # fmt: skip
        if loader.data_id != state.get("data_id"):
            raise ResumeError("the licence policy selects different data than the saved run used",
                              codes=["selection_mismatch"])  # fmt: skip
        return loader
