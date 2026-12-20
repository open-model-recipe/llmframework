"""VRAM and GPU-hour estimation, and model-size recommendation.

Spec: ``docs/SPEC.md`` §4 (invariants E1–E17).

An estimate has one of two bases. **Analytic**: from the constants below. ``c_full = 6``
is the standard forward-plus-backward approximation; the LoRA figure, the MFU range and
the activation-memory constants are heuristics. **Calibrated**: a short benchmark
(``llmframework.calibrate``) replaces those heuristics with measurements. Weights,
gradients and optimizer state are arithmetic on either basis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Sequence

from llmframework.errors import ResourceError

if TYPE_CHECKING:
    from llmframework.calibrate import Calibration

GIB = 1024**3

# FLOPs per active parameter per training token, by method.
FLOPS_PER_PARAM_TOKEN: Mapping[str, float] = {"full": 6.0, "lora": 4.0, "qlora": 4.0}

VERDICTS = ("fits", "marginal", "exceeds")

METHODS = ("full", "lora", "qlora")  # also the order in which `recommend` tries them

# --- Memory constants. Everything marked "placeholder" is uncalibrated: a probe run is
# --- meant to replace it (§4.3).
QUANTIZED_WEIGHT_BYTES = 0.5  # 4-bit frozen weights under QLoRA
ADAPTER_BYTES = 4.0  # LoRA adapters, their gradients and optimizer states are fp32
OPTIMIZER_STATES = 2  # AdamW: first and second moment
ACTIVATION_BYTES = 2.0  # activations under bf16 autocast
LORA_TRAINABLE_FRACTION = 0.005  # adapter size assumed when a workload does not give one


@dataclass(frozen=True)
class Range:
    low: float
    expected: float
    high: float


# Model FLOPs utilisation: the share of a device's peak FLOP/s that training achieves.
MFU = Range(low=0.20, expected=0.35, high=0.50)

# Placeholder: tensors of size (batch × seq × d_model) kept per layer for the backward pass.
ACTIVATIONS_PER_LAYER = Range(low=8.0, expected=16.0, high=24.0)
# Placeholder: runtime context in GiB, and the fragmentation margin as a share of the rest.
RUNTIME_GIB = Range(low=0.5, expected=0.75, high=1.0)
FRAGMENTATION = Range(low=0.03, expected=0.07, high=0.10)
# Share of linear speed-up kept when training on several devices.
SCALING_EFFICIENCY = Range(low=0.80, expected=0.90, high=1.00)

# --- Margins applied to a calibrated estimate, as (low, expected, high). Placeholders too,
# --- but far smaller than the analytic ranges they replace.
# Time a benchmark does not see (data loading, checkpoint writes, evaluation), as a share
# of the measured step time:
UNMEASURED_TIME = (0.0, 0.10, 0.30)
# Error from the benchmarked copy not being the real architecture, as a share of the
# measured activation memory:
EXTRAPOLATION = (0.0, 0.05, 0.15)
# Memory the allocator holds beyond what tensors use, as a multiple of the most the
# benchmark saw at any depth:
ALLOCATOR_SLACK = (0.5, 1.0, 1.5)


@dataclass(frozen=True)
class Hardware:
    name: str
    vram_gib: float  # per device
    # Per device, at the training precision. May be None when the estimate is calibrated:
    # a benchmark measures the speed, so the device's rated peak is not needed.
    peak_flops: float | None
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
    # Parameters of an input embedding table that is not shared with the output layer:
    # vocabulary × width. Looking a token up costs no compute, so they are held in memory
    # but left out of the FLOP count. Leave at 0 when input and output embeddings are tied.
    embedding_params: float = 0.0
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
    basis: str = "analytic"  # "analytic" (constants) | "calibrated" (a benchmark on this device)


def _check(workload: Workload, hardware: Hardware, mfu: Range, measured_speed: bool = False) -> None:
    if workload.method not in METHODS:
        raise ValueError(f"unknown method {workload.method!r}; expected one of {', '.join(METHODS)}")
    positive = {
        "params": workload.params, "train_tokens": workload.train_tokens, "seq_len": workload.seq_len,
        "batch_size": workload.batch_size, "d_model": workload.d_model, "n_layers": workload.n_layers,
        "weight_bytes": workload.weight_bytes, "vram_gib": hardware.vram_gib, "count": hardware.count,
    }  # fmt: skip
    if hardware.peak_flops is None:
        if not measured_speed:
            raise ValueError("peak_flops is needed unless a calibration measured the training speed")
    else:
        positive["peak_flops"] = hardware.peak_flops
    bad = [name for name, value in positive.items() if not (math.isfinite(value) and value > 0)]
    if bad:
        raise ValueError(f"must be positive and finite: {', '.join(bad)}")
    computed = workload.active_params if workload.active_params is not None else workload.params
    if not (math.isfinite(workload.embedding_params) and 0 <= workload.embedding_params < computed):
        raise ValueError("embedding_params must be at least 0 and less than the parameters a token passes through")
    if not 0 < mfu.low <= mfu.expected <= mfu.high <= 1:
        raise ValueError("MFU must satisfy 0 < low <= expected <= high <= 1")


def trainable_params(workload: Workload) -> float:
    """Parameters that receive gradients."""
    if workload.trainable_params is not None:
        return workload.trainable_params
    return workload.params if workload.method == "full" else workload.params * LORA_TRAINABLE_FRACTION


def estimate(
    workload: Workload,
    hardware: Hardware,
    mfu: Range = MFU,
    *,
    calibration: "Calibration | None" = None,
) -> Estimate:
    """VRAM per device, GPU-hours and wall-clock time for one training workload (E1–E8).

    With a ``calibration`` (E10–E17), measured speed replaces ``peak_flops × MFU`` and
    measured working memory replaces the activation and fragmentation constants. A
    calibration made for another shape or device raises ``CalibrationError``.
    """
    if calibration is not None:
        calibration.check(workload, hardware)  # E13
    measured_speed = calibration is not None and calibration.has_throughput
    measured_memory = calibration is not None and calibration.has_memory
    _check(workload, hardware, mfu, measured_speed)
    method = workload.method
    trainable = trainable_params(workload)
    active = workload.active_params if workload.active_params is not None else workload.params
    active -= workload.embedding_params  # E19: an embedding lookup is not a matrix product

    # ---- compute (E1, E2): only the parameters a token passes through cost FLOPs
    flops = FLOPS_PER_PARAM_TOKEN[method] * active * workload.train_tokens
    if measured_speed:  # E10: the benchmark is the best case; real runs also load data, checkpoint, evaluate
        # E20: the output layer's cost is in the measured fixed time, so only the layers are scaled
        body = active - calibration.head_params if active > calibration.head_params else active
        steps = workload.train_tokens / calibration.tokens_per_step
        best = steps * calibration.seconds_per_step(body) / 3600
        gpu_hours = Range(
            best * (1 + UNMEASURED_TIME[0]) / (1 + calibration.timing_error),  # E12: noise cuts both ways
            best * (1 + UNMEASURED_TIME[1]),
            best * (1 + UNMEASURED_TIME[2]) * (1 + calibration.timing_error),  # E12
        )
    else:
        gpu_hours = Range(*(flops / (hardware.peak_flops * u) / 3600 for u in (mfu.high, mfu.expected, mfu.low)))
    if hardware.count == 1:
        wall_hours = gpu_hours
    else:
        wall_hours = Range(
            gpu_hours.low / (hardware.count * SCALING_EFFICIENCY.high),
            gpu_hours.expected / (hardware.count * SCALING_EFFICIENCY.expected),
            gpu_hours.high / (hardware.count * SCALING_EFFICIENCY.low),
        )

    # ---- memory (E4–E6): every parameter is held, whether or not a token uses it
    if method == "full":
        trainable_bytes = workload.weight_bytes
        weights = workload.params * workload.weight_bytes
    else:
        trainable_bytes = ADAPTER_BYTES
        frozen_bytes = min(workload.weight_bytes, QUANTIZED_WEIGHT_BYTES) if method == "qlora" else workload.weight_bytes
        weights = workload.params * frozen_bytes + trainable * ADAPTER_BYTES
    gradients = trainable * trainable_bytes
    optimizer = trainable * trainable_bytes * OPTIMIZER_STATES
    certain = weights + gradients + optimizer  # arithmetic, not heuristic

    token_slab = workload.batch_size * workload.seq_len * workload.d_model * ACTIVATION_BYTES

    def activations(per_layer: float) -> float:
        if workload.grad_checkpointing:  # one boundary tensor per layer, plus one layer recomputed in full
            return token_slab * (workload.n_layers + per_layer)
        return token_slab * workload.n_layers * per_layer

    def total(point: str) -> tuple[float, float, float]:
        if measured_memory:  # E11: one layer's working memory, times the real depth
            margin = EXTRAPOLATION[("low", "expected", "high").index(point)]
            if point == "high":
                margin += calibration.memory_error
            acts = workload.n_layers * calibration.activation_bytes_per_layer * (1 + margin)
            fixed = calibration.fixed_bytes
            held = calibration.held_bytes * ALLOCATOR_SLACK[("low", "expected", "high").index(point)]
            overhead = fixed + getattr(RUNTIME_GIB, point) * GIB + held
        else:
            acts = activations(getattr(ACTIVATIONS_PER_LAYER, point))
            overhead = getattr(RUNTIME_GIB, point) * GIB + getattr(FRAGMENTATION, point) * (certain + acts)
        return acts, overhead, certain + acts + overhead

    acts, overhead, expected = total("expected")
    vram = Range(total("low")[2] / GIB, expected / GIB, total("high")[2] / GIB)
    breakdown = {
        "weights": weights / GIB,
        "gradients": gradients / GIB,
        "optimizer": optimizer / GIB,
        "activations": acts / GIB,
        "overhead": overhead / GIB,
    }

    # ---- verdict (E7)
    ran_out = calibration is not None and calibration.exceeded_at is not None
    if ran_out:  # E15: a shallower copy of this model already ran out of memory on this device
        verdict, suggestions = "exceeds", _suggestions(workload)
    elif vram.high <= hardware.vram_gib:
        verdict, suggestions = "fits", ()
    elif vram.expected <= hardware.vram_gib:
        verdict = "marginal"
        suggestions = ("run a probe: the expected figure fits but the upper bound does not",)
    else:
        verdict, suggestions = "exceeds", _suggestions(workload)

    if measured_speed:
        depths = ", ".join(str(m.layers) for m in sorted(calibration.measurements, key=lambda m: m.layers))
        speed = (
            f"speed measured by a benchmark on {calibration.device}"
            + (f" on {calibration.created}" if calibration.created else "")
            + f": a copy of the model {depths} layers deep, {calibration.tokens_per_step} tokens per step, "
            f"extrapolated to {workload.n_layers} layers (calibration {calibration.id[:12]})",
            f"each step also takes a measured {calibration.fixed_seconds_per_step:.3g} s that does not depend on "
            f"depth (output layer, loss), valid for a vocabulary of {calibration.shape.vocab_size}",
            f"the benchmark is the best case: data loading, checkpoints and evaluation add an assumed "
            f"{UNMEASURED_TIME[1]:.0%} (up to {UNMEASURED_TIME[2]:.0%}); timing varied by "
            f"{calibration.timing_error:.0%}",
        )
    else:
        speed = (
            f"compute: {FLOPS_PER_PARAM_TOKEN[method]:g} FLOPs per active parameter per token for {method}"
            + ("" if method == "full" else " (a heuristic, not yet calibrated)"),
            f"MFU (share of peak FLOP/s achieved) between {mfu.low:g} and {mfu.high:g}, expected {mfu.expected:g}",
            f"device peak of {hardware.peak_flops:.3g} FLOP/s as given for {hardware.name}; not verified",
        )
    if measured_memory:
        working = (
            f"activation memory measured by the benchmark: {calibration.activation_bytes_per_layer / GIB:.3g} GiB "
            f"per layer and {calibration.fixed_bytes / GIB:.3g} GiB fixed, with {EXTRAPOLATION[1]:.0%} "
            f"(up to {EXTRAPOLATION[2]:.0%}) added because the copy is not the real architecture",
            f"overhead: {RUNTIME_GIB.expected:g} GiB runtime outside the framework's counters (assumed, not "
            f"measured), plus the {calibration.held_bytes / GIB:.3g} GiB the allocator held beyond what tensors "
            f"used in the benchmark",
        )
    else:
        working = (
            f"activation memory is an uncalibrated placeholder: {ACTIVATIONS_PER_LAYER.low:g} to "
            f"{ACTIVATIONS_PER_LAYER.high:g} tensors of batch × context × width per layer, at "
            f"{ACTIVATION_BYTES:g} bytes" + (", with gradient checkpointing" if workload.grad_checkpointing else "")
            + (" (the benchmark device does not report memory)" if calibration is not None else ""),
            f"overhead: {RUNTIME_GIB.expected:g} GiB runtime plus {FRAGMENTATION.expected:.0%} fragmentation",
        )
    extra = tuple(calibration.notes) if calibration is not None else ()
    if ran_out:
        extra += (f"the benchmark ran out of memory at {calibration.exceeded_at} layers; the model has "
                  f"{workload.n_layers}",)  # fmt: skip

    assumptions = (
        *speed,
        f"weights at {workload.weight_bytes:g} bytes per parameter"
        + (f", frozen weights quantised to {QUANTIZED_WEIGHT_BYTES:g} bytes" if method == "qlora" else ""),
        f"{trainable:.3g} trainable parameters at {trainable_bytes:g} bytes, AdamW with {OPTIMIZER_STATES} states"
        + ("" if workload.trainable_params is not None or method == "full"
           else f" (adapters assumed to be {LORA_TRAINABLE_FRACTION:.1%} of the model)"),
        *working,
        *extra,
        "every device holds a full copy of the model (data parallel, no sharding)"
        + ("" if hardware.count == 1
           else f"; {hardware.count} devices keep {SCALING_EFFICIENCY.low:.0%} to "
                f"{SCALING_EFFICIENCY.high:.0%} of linear speed-up"),
    )  # fmt: skip
    basis = "calibrated" if (measured_speed or measured_memory or ran_out) else "analytic"  # E14
    return Estimate(vram, gpu_hours, wall_hours, verdict, breakdown, assumptions, suggestions, basis)


def _suggestions(workload: Workload) -> tuple[str, ...]:
    """What to change when a workload does not fit, cheapest change first (E7)."""
    out = []
    if not workload.grad_checkpointing:
        out.append("enable gradient checkpointing (less activation memory, slower steps)")
    if workload.batch_size > 1:
        out.append("use a smaller micro-batch with gradient accumulation")
    if workload.method == "full":
        out.append("train LoRA adapters instead of all weights")
    if workload.method != "qlora":
        out.append("use QLoRA: 4-bit frozen weights with LoRA adapters")
    out += [
        "shorten the context length",
        "choose a smaller model",
        "use devices with more VRAM, or a backend that shards the model across devices",
    ]
    return tuple(out)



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
    calibrations: "Sequence[Calibration]" = (),
) -> Recommendation:
    """The largest candidate that fits memory and budget (E9).

    Raises ``ResourceError`` (codes ``insufficient_vram``, ``insufficient_budget`` and, for
    scratch, ``insufficient_data``) when nothing qualifies.

    ``scratch`` trains all weights and also needs ``min_tokens_per_param`` tokens of data
    per parameter. ``base`` tries ``full``, then ``lora``, then ``qlora`` for each
    candidate. Only a ``fits`` verdict qualifies, and the *expected* GPU-hours must be
    within the budget. Each option uses the first of ``calibrations`` that applies to it,
    and the analytic estimate otherwise (E17).
    """
    if mode not in ("base", "scratch"):
        raise ValueError(f"unknown mode {mode!r}")
    if not candidates:
        raise ValueError("no candidates given")
    train_tokens = dataset_tokens * epochs
    methods = ("full",) if mode == "scratch" else METHODS
    ladder = sorted(candidates, key=lambda c: c.params, reverse=True)
    passed_over: list[str] = []

    if mode == "scratch":
        largest_trainable = dataset_tokens / min_tokens_per_param
        enough = [c for c in ladder if c.params <= largest_trainable]
        passed_over += [
            f"{c.name}: {dataset_tokens / c.params:.3g} tokens per parameter, below the minimum of "
            f"{min_tokens_per_param:g}"
            for c in ladder if c.params > largest_trainable
        ]  # fmt: skip
        if not enough:
            smallest = ladder[-1]
            raise ResourceError(
                f"{dataset_tokens:.3g} tokens can train at most {largest_trainable:.3g} parameters from scratch at "
                f"{min_tokens_per_param:g} tokens per parameter; the smallest candidate ({smallest.name}) has "
                f"{smallest.params:.3g}. Adapt an existing checkpoint (base mode) instead, or add data.",
                codes=["insufficient_data"],
            )
        ladder = enough

    fits_memory = False
    least_memory: tuple[float, str] | None = None
    least_hours: tuple[float, str] | None = None
    for candidate in ladder:
        for method in methods:
            workload = Workload(
                params=candidate.params, train_tokens=train_tokens, seq_len=seq_len, batch_size=batch_size,
                d_model=candidate.d_model, n_layers=candidate.n_layers, method=method,
            )  # fmt: skip
            calibration = next((c for c in calibrations if not c.problems(workload, hardware)), None)  # E17
            result = estimate(workload, hardware, calibration=calibration)
            label = f"{candidate.name} with {method}"
            if result.verdict != "fits":
                if least_memory is None or result.vram_gib.high < least_memory[0]:
                    least_memory = (result.vram_gib.high, label)
                passed_over.append(
                    f"{label}: needs up to {result.vram_gib.high:.3g} GiB, {hardware.name} has {hardware.vram_gib:g}"
                )
                continue
            fits_memory = True
            if result.gpu_hours.expected > max_gpu_hours:
                if least_hours is None or result.gpu_hours.expected < least_hours[0]:
                    least_hours = (result.gpu_hours.expected, label)
                passed_over.append(
                    f"{label}: about {result.gpu_hours.expected:.3g} GPU-hours, over the budget of {max_gpu_hours:g}"
                )
                continue
            reasons = [
                f"{label} is the largest option that fits: up to {result.vram_gib.high:.3g} GiB of "
                f"{hardware.vram_gib:g} GiB, and about {result.gpu_hours.expected:.3g} of {max_gpu_hours:g} GPU-hours "
                f"(between {result.gpu_hours.low:.3g} and {result.gpu_hours.high:.3g})",
            ]
            if result.gpu_hours.high > max_gpu_hours:  # E18
                reasons.append(
                    f"warning: the budget covers the expected cost but not the upper bound of "
                    f"{result.gpu_hours.high:.3g} GPU-hours; the run stops when the budget is spent"
                )
            if mode == "scratch":
                reasons.append(
                    f"{dataset_tokens / candidate.params:.3g} tokens of data per parameter, at least the "
                    f"{min_tokens_per_param:g} required"
                )
            return Recommendation(candidate, method, result, tuple(reasons + passed_over))

    if not fits_memory:
        assert least_memory is not None
        raise ResourceError(
            f"nothing fits {hardware.vram_gib:g} GiB on {hardware.name}: the closest is {least_memory[1]}, which "
            f"needs up to {least_memory[0]:.3g} GiB",
            codes=["insufficient_vram"],
        )
    assert least_hours is not None
    raise ResourceError(
        f"nothing that fits memory is within {max_gpu_hours:g} GPU-hours: the cheapest is {least_hours[1]}, at "
        f"about {least_hours[0]:.3g} GPU-hours",
        codes=["insufficient_budget"],
    )
