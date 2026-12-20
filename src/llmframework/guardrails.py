"""Training-stability guardrails: loss spikes, non-finite losses, MoE router collapse.

Spec: ``docs/SPEC.md`` §9 (invariants S1–S4).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class Action(Enum):
    CONTINUE = "continue"
    ROLLBACK = "rollback"  # restore the last good checkpoint and loader state, then perturb
    ABORT = "abort"


@dataclass(frozen=True)
class StabilityPolicy:
    loss_spike_factor: float  # spike when loss > factor × running baseline
    window: int = 20  # steps in the running baseline
    max_rollbacks: int = 2
    # MoE only: minimum expert-load entropy as a fraction of the maximum (uniform load = 1.0).
    min_router_entropy: float | None = None


@dataclass(frozen=True)
class Budget:
    """The hard limits of a run (S5). An estimate says what a run should cost; this is
    what stops it when it costs more."""

    max_gpu_hours: float | None = None
    max_train_tokens: float | None = None

    def check(self, *, gpu_hours: float, train_tokens: float) -> Action:
        """ABORT once either limit is passed. A figure that is not a finite number also
        aborts: an unknown spend cannot be shown to be within budget."""
        for spent, limit in ((gpu_hours, self.max_gpu_hours), (train_tokens, self.max_train_tokens)):
            if not math.isfinite(spent) or (limit is not None and spent > limit):
                return Action.ABORT
        return Action.CONTINUE


def router_entropy(expert_load: Sequence[float]) -> float:
    """Entropy of the expert load as a fraction of its maximum: 1.0 is perfectly balanced,
    0.0 is one expert taking everything. Unusable input (negative, non-finite, all zero)
    scores 0.0, so it is treated as a collapse rather than ignored."""
    loads = [float(x) for x in expert_load]
    if not loads or any(not math.isfinite(x) or x < 0 for x in loads):
        return 0.0
    total = sum(loads)
    if total <= 0:
        return 0.0
    if len(loads) == 1:
        return 1.0
    entropy = -sum((x / total) * math.log(x / total) for x in loads if x > 0)
    return entropy / math.log(len(loads))


class StabilityMonitor:
    """Decides, step by step, whether training continues, rolls back or aborts.

    The running baseline is the mean of the last ``window`` *accepted* losses. A step that
    triggers a rollback is never added to it, so the same spike is caught again after the
    rollback (S2). The rollback count is for the whole run and never resets (S3).
    """

    def __init__(self, policy: StabilityPolicy, rollbacks: int = 0):
        """``rollbacks`` is the count already used by a run that is being resumed (S3)."""
        if policy.loss_spike_factor <= 1:
            raise ValueError("loss_spike_factor must be greater than 1")
        if policy.window < 1 or policy.max_rollbacks < 0:
            raise ValueError("window must be at least 1 and max_rollbacks at least 0")
        self.policy = policy
        self._losses: deque[float] = deque(maxlen=policy.window)
        self._rollbacks = rollbacks
        self._aborted = False
        self.last_reason: str | None = None  # why the last non-CONTINUE action was returned

    def observe(self, step: int, loss: float, *, expert_load: Sequence[float] | None = None) -> Action:
        """Feed one training step; returns what the trainer must do next."""
        if self._aborted:
            return Action.ABORT
        reason = self._problem(loss, expert_load)
        if reason is None:
            self._losses.append(float(loss))
            return Action.CONTINUE
        self.last_reason = reason
        if self._rollbacks >= self.policy.max_rollbacks:
            self._aborted = True
            return Action.ABORT
        self._rollbacks += 1
        return Action.ROLLBACK

    def _problem(self, loss: float, expert_load: Sequence[float] | None) -> str | None:
        if not math.isfinite(loss):
            return "non_finite_loss"
        if self._losses:
            baseline = sum(self._losses) / len(self._losses)
            if loss > self.policy.loss_spike_factor * baseline:
                return "loss_spike"
        if expert_load is not None and self.policy.min_router_entropy is not None:
            if router_entropy(expert_load) < self.policy.min_router_entropy:  # S4
                return "router_collapse"
        return None

    @property
    def rollbacks(self) -> int:
        return self._rollbacks
