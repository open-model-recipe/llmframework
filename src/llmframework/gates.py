"""Checkpoint promotion gates. Fail closed: anything unknown blocks.

Spec: ``docs/SPEC.md`` §11 (invariants G1–G9).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

_EPSILON = 1e-12  # so a change of exactly the tolerance is not failed by float rounding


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
    """Decide whether ``candidate`` may replace ``baseline``.

    Every gate is evaluated and every failure reported (G2). Anything that cannot be
    established counts against the candidate: a missing or non-finite metric, a baseline
    that cannot be compared with, an integrity flag.
    """
    failures: list[Failure] = []

    def fail(metric: str, reason: str) -> None:
        failure = Failure(metric, reason)
        if failure not in failures:
            failures.append(failure)

    for flag in sorted(candidate.flags):  # G8
        fail(flag, "integrity")

    comparable = baseline is not None
    if baseline is not None:  # G7: same eval set, judge and constitution, or no comparison
        for role in sorted(set(baseline.locks) | set(candidate.locks)):
            if candidate.locks.get(role) != baseline.locks.get(role):
                fail(role, "incomparable")
                comparable = False

    def read(report: EvalReport, metric: str) -> tuple[float | None, str | None]:
        value = report.metrics.get(metric)
        if value is None:
            return None, "missing"
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None, "not_finite"
        return float(value), None

    def baseline_value(metric: str) -> float | None:
        """The baseline's value, or None after recording why there is nothing to compare with."""
        if baseline is None:
            if not bootstrap:
                fail(metric, "no_baseline")  # G6
            return None
        if not comparable:
            return None  # already reported as incomparable
        value, problem = read(baseline, metric)
        if problem:
            fail(metric, "no_baseline")
        return value

    for gate in gates:
        if isinstance(gate, DivergenceGate):
            reward, reward_problem = read(candidate, gate.reward_metric)
            verified, verified_problem = read(candidate, gate.verified_metric)
            if reward_problem:
                fail(gate.reward_metric, reward_problem)
            if verified_problem:
                fail(gate.verified_metric, verified_problem)
            base_reward = baseline_value(gate.reward_metric)
            base_verified = baseline_value(gate.verified_metric)
            if None in (reward, verified, base_reward, base_verified):
                continue
            if base_reward == 0 or base_verified == 0:
                # A relative gain from zero is undefined, so the check cannot be made.
                fail(gate.reward_metric, "no_baseline")
                continue
            reward_gain = (reward - base_reward) / abs(base_reward)
            verified_gain = (verified - base_verified) / abs(base_verified)
            if reward_gain - verified_gain > gate.max_gap + _EPSILON:  # G9
                fail(gate.reward_metric, "reward_divergence")
            continue

        value, problem = read(candidate, gate.metric)
        if problem:  # G3
            fail(gate.metric, problem)
            continue
        if gate.floor is not None:  # G5: absolute, with or without a baseline
            below = value < gate.floor if gate.higher_is_better else value > gate.floor
            if below:
                fail(gate.metric, "below_floor")
        if gate.max_regression is not None:
            reference = baseline_value(gate.metric)
            if reference is None:
                continue
            worse_by = (reference - value) if gate.higher_is_better else (value - reference)  # G4
            if worse_by <= 0:
                continue
            relative = worse_by / abs(reference) if reference != 0 else math.inf
            if relative > gate.max_regression + _EPSILON:  # G1
                fail(gate.metric, "regression")

    return Decision(promoted=not failures, failures=tuple(failures))
