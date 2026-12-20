"""Training-stability guardrails: loss spikes, non-finite losses, MoE router collapse.

Spec: ``docs/SPEC.md`` §9 (invariants S1–S4).
"""

from __future__ import annotations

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


class StabilityMonitor:
    def __init__(self, policy: StabilityPolicy):
        raise NotImplementedError

    def observe(self, step: int, loss: float, *, expert_load: Sequence[float] | None = None) -> Action:
        """Feed one training step; returns what the trainer must do next."""
        raise NotImplementedError

    @property
    def rollbacks(self) -> int:
        raise NotImplementedError
