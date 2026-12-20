"""Checkpoint promotion gates. Fail closed: anything unknown blocks.

Spec: ``docs/SPEC.md`` §11 (invariants G1–G9).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass(frozen=True)
class EvalReport:
    metrics: Mapping[str, float]
    # Hashes of what produced the metrics: eval set, judge, constitution. Candidate and
    # baseline are only comparable when these are identical (G7).
    locks: Mapping[str, str] = field(default_factory=dict)
    # Integrity flags raised during evaluation, e.g. "protected_path_modified" (G8).
    flags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Gate:
    metric: str
    higher_is_better: bool = True
    # Absolute bound: a minimum when higher is better, a maximum otherwise (G5).
    floor: float | None = None
    # Largest tolerated relative worsening against the baseline, e.g. 0.01 = 1% (G1).
    max_regression: float | None = None


@dataclass(frozen=True)
class DivergenceGate:
    """Blocks when the training reward improved much more than the verified held-out
    metric did: the signature of reward hacking (G9)."""

    reward_metric: str
    verified_metric: str
    max_gap: float  # largest allowed (relative reward gain − relative verified gain)


@dataclass(frozen=True)
class Failure:
    # The metric that failed; for "incomparable" the lock role, for "integrity" the flag,
    # for "reward_divergence" the reward metric.
    metric: str
    # "regression" | "below_floor" | "missing" | "not_finite" | "no_baseline" |
    # "incomparable" | "integrity" | "reward_divergence"
    reason: str


@dataclass(frozen=True)
class Decision:
    promoted: bool
    failures: tuple[Failure, ...]


def evaluate_promotion(
    candidate: EvalReport,
    baseline: EvalReport | None,
    gates: Sequence[Gate | DivergenceGate],
    *,
    bootstrap: bool = False,  # explicit first promotion with no baseline (G6)
) -> Decision:
    raise NotImplementedError
