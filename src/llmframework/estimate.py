"""VRAM and GPU-hour estimation, and model-size recommendation.

Spec: ``docs/SPEC.md`` §4 (invariants E1–E9).

The constants below are the documented defaults. ``c_full = 6`` is the standard
forward-plus-backward approximation; the LoRA figure and the MFU range are heuristics that
the probe (measure a few real steps) is meant to replace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

GIB = 1024**3

# FLOPs per active parameter per training token, by method.
FLOPS_PER_PARAM_TOKEN: Mapping[str, float] = {"full": 6.0, "lora": 4.0, "qlora": 4.0}

VERDICTS = ("fits", "marginal", "exceeds")


@dataclass(frozen=True)
class Range:
    low: float
    expected: float
    high: float


# Model FLOPs utilisation: the share of a device's peak FLOP/s that training achieves.
MFU = Range(low=0.20, expected=0.35, high=0.50)


@dataclass(frozen=True)
class Hardware:
    name: str
    vram_gib: float  # per device
    peak_flops: float  # per device, at the training precision
    count: int = 1


@dataclass(frozen=True)
class Workload:
    params: float  # total parameters
    train_tokens: float  # dataset tokens × epochs
    seq_len: int
    batch_size: int  # micro-batch per device
    d_model: int
    n_layers: int
    method: str = "full"  # "full" | "lora" | "qlora"
    trainable_params: float | None = None  # defaults to ``params`` for full training
    active_params: float | None = None  # per-token parameters for MoE; defaults to ``params``
    weight_bytes: float = 2.0  # bf16; qlora implies ~0.5 for frozen weights
    grad_checkpointing: bool = False


@dataclass(frozen=True)
class Estimate:
    vram_gib: Range  # per device
    gpu_hours: Range
    wall_hours: Range
    verdict: str  # one of VERDICTS
    breakdown: Mapping[str, float]  # GiB by component: weights, gradients, optimizer, activations, overhead
    assumptions: tuple[str, ...]
    suggestions: tuple[str, ...]  # non-empty when the verdict is "exceeds"


def estimate(workload: Workload, hardware: Hardware, mfu: Range = MFU) -> Estimate:
    raise NotImplementedError


@dataclass(frozen=True)
class Candidate:
    name: str
    params: float
    d_model: int
    n_layers: int


@dataclass(frozen=True)
class Recommendation:
    candidate: Candidate
    method: str
    estimate: Estimate
    reasons: tuple[str, ...]


def recommend(
    candidates: Sequence[Candidate],
    *,
    mode: str,  # "base" | "scratch"
    dataset_tokens: float,
    hardware: Hardware,
    max_gpu_hours: float,
    seq_len: int,
    batch_size: int,
    epochs: float = 1.0,
    min_tokens_per_param: float = 20.0,
) -> Recommendation:
    """The largest candidate that fits memory and budget (E9).

    Raises ``ResourceError`` (codes ``insufficient_vram``, ``insufficient_budget`` and, for
    scratch, ``insufficient_data``) when nothing qualifies.
    """
    raise NotImplementedError
