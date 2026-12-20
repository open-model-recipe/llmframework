"""Contract for sandboxed agentic-RL environments and reward acceptance.

Spec: ``docs/SPEC.md`` §10.3 (invariants R1–R3).

This module defines *what an environment must provide and prove*. It does not provide the
sandbox itself; isolation technology needs its own security review.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from llmframework.errors import RewardIntegrityError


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

    Only a *positive* reward needs proof. A zero or negative reward is returned as it is:
    there is nothing to gain by faking a failure. Whether the agent's context was compacted
    plays no part in the decision.
    """
    codes: list[str] = []
    problems: list[str] = []

    before, after = dict(episode.protected_before), dict(episode.protected_after)
    if before != after:  # R2: edited, deleted or added
        changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
        codes.append("protected_path_modified")
        problems.append(f"protected files changed during the episode: {', '.join(changed)}")

    if not math.isfinite(episode.reward):
        codes.append("reward_not_finite")
        problems.append("the reward is not a finite number")
    elif episode.reward > 0:
        verification = episode.verification
        if verification is None or not verification.verified or not verification.evidence_sha256:  # R1
            codes.append("unverified_reward")
            problems.append("a positive reward needs a passed verification with recorded evidence")

    if codes:
        raise RewardIntegrityError("; ".join(problems), codes=codes)
    return float(episode.reward)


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
