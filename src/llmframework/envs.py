"""Contract for sandboxed agentic-RL environments and reward acceptance.

Spec: ``docs/SPEC.md`` §10.3 (invariants R1–R3).

This module defines *what an environment must provide and prove*. It does not provide the
sandbox itself; isolation technology needs its own security review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol


@dataclass(frozen=True)
class Verification:
    verified: bool
    verifier: str  # e.g. "hidden-tests", "citation-resolver"
    evidence_sha256: str | None  # hash of the verifier's output


@dataclass(frozen=True)
class Episode:
    reward: float
    verification: Verification | None
    # SHA-256 of every protected file (tests, verifier, reward code) before and after.
    protected_before: Mapping[str, str] = field(default_factory=dict)
    protected_after: Mapping[str, str] = field(default_factory=dict)
    compactions: int = 0  # how many times the agent's context was compacted


def accept_reward(episode: Episode) -> float:
    """The reward that may be used for training.

    Raises ``RewardIntegrityError`` with ``unverified_reward`` (R1) or
    ``protected_path_modified`` (R2). Returns ``0.0`` for an episode with no reward and no
    verification (R3).
    """
    raise NotImplementedError


class Environment(Protocol):
    """A repo/test/tool loop the agent acts in."""

    def reset(self, task: str, seed: int) -> Any:
        """Start an episode; returns the first observation. Deterministic in ``seed``."""

    def step(self, action: Any) -> tuple[Any, bool]:
        """Apply one tool call; returns (observation, done)."""

    def snapshot(self) -> bytes:
        """Serialise the full environment state, for context-compaction recovery."""

    def restore(self, snapshot: bytes) -> None:
        """Return to a snapshot. An episode resumed from (snapshot, compacted context)
        must reach the same verification outcome as one that was never compacted."""

    def verify(self) -> Verification:
        """Run the held-out verifier (e.g. hidden tests) outside the agent's reach."""
