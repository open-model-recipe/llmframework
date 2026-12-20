"""Calibration of the estimator from a short benchmark.

Spec: ``docs/SPEC.md`` §4.5 (invariants E10–E17).

A benchmark trains a *shallow copy* of the model for a few steps: the real width, context
length, batch size and method, but only a handful of layers, at two or more depths. Step
time and peak memory both grow linearly with depth, so a straight line through the
measurements gives the cost of one layer and the fixed overhead, and the full depth is an
extrapolation. Nothing is downloaded, and it works on a device the full model would not
fit on, which is when the estimate matters most.

This module is the pure half: the ``Calibration`` record and the arithmetic. It imports no
training library. ``llmframework.benchmark`` is the half that runs the steps.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from llmframework.errors import CalibrationError
from llmframework.manifest import canonical_json

if TYPE_CHECKING:
    from llmframework.estimate import Hardware, Workload

SPEC_VERSION = 1


@dataclass(frozen=True)
class Shape:
    """What was benchmarked. A calibration only applies to a workload of the same shape."""

    d_model: int
    seq_len: int
    batch_size: int
    method: str  # "full" | "lora" | "qlora" (qlora is run as lora: see ``Calibration.notes``)
    grad_checkpointing: bool
    weight_bytes: float
    n_heads: int
    vocab_size: int
    mlp_ratio: float = 4.0
    lora_rank: int = 16

    # The fields that must equal the workload's for the calibration to apply.
    MATCHED = ("d_model", "seq_len", "batch_size", "method", "grad_checkpointing", "weight_bytes")


@dataclass(frozen=True)
class Measurement:
    """A few training steps of the shallow copy at one depth."""

    layers: int
    seconds_per_step: float  # the fastest measured step: interference only ever adds time
    spread: float  # (median − fastest) / fastest: how far a typical step was from the fastest
    steps: int  # steps measured, after warm-up
    layer_params: float  # parameters a token passes through in one layer of the copy
    # Memory, where the device reports it (CUDA does; a CPU run leaves these as None):
    peak_bytes: float | None = None  # peak allocated by tensors
    reserved_bytes: float | None = None  # peak held by the allocator, fragmentation included
    static_bytes: float | None = None  # the copy's own weights, gradients and optimizer states


def _fit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    """Least-squares line through the points: (slope, intercept, largest relative miss)."""
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    spread_x = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / spread_x
    intercept = mean_y - slope * mean_x
    miss = max(abs(slope * x + intercept - y) / abs(y) for x, y in zip(xs, ys) if y)
    return slope, intercept, miss


@dataclass(frozen=True)
class Calibration:
    device: str  # must equal ``Hardware.name`` for the calibration to apply
    software: Mapping[str, str]  # e.g. {"torch": "2.16.0", "cuda": "12.8"}
    shape: Shape
    measurements: tuple[Measurement, ...]
    # Set when the copy ran out of memory at this depth. The full model is at least as deep,
    # so this alone settles the verdict (E15).
    exceeded_at: int | None = None
    created: str = ""  # ISO 8601, for the reader; not used in any calculation
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        depths = [m.layers for m in self.measurements]
        if len(set(depths)) != len(depths):
            raise CalibrationError("two measurements at the same depth", codes=["invalid_measurements"])
        for m in self.measurements:
            numbers = [m.seconds_per_step, m.layer_params, m.layers, m.steps]
            if not all(math.isfinite(x) and x > 0 for x in numbers) or not (math.isfinite(m.spread) and m.spread >= 0):
                raise CalibrationError(f"unusable measurement at depth {m.layers}", codes=["invalid_measurements"])
        if len(self.measurements) < 2 and self.exceeded_at is None:
            raise CalibrationError("a calibration needs at least two depths", codes=["too_few_measurements"])

    # ------------------------------------------------------------------------ identity

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": SPEC_VERSION,
            "device": self.device,
            "software": dict(self.software),
            "shape": {f.name: getattr(self.shape, f.name) for f in dataclasses.fields(self.shape)},
            "measurements": [dataclasses.asdict(m) for m in sorted(self.measurements, key=lambda m: m.layers)],
            "exceeded_at": self.exceeded_at,
            "created": self.created,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "Calibration":
        try:
            if document["spec"] != SPEC_VERSION:
                raise CalibrationError(f"unsupported calibration spec {document['spec']!r}", codes=["unsupported_spec"])
            return cls(
                device=document["device"],
                software=dict(document["software"]),
                shape=Shape(**document["shape"]),
                measurements=tuple(Measurement(**m) for m in document["measurements"]),
                exceeded_at=document.get("exceeded_at"),
                created=document.get("created", ""),
                notes=tuple(document.get("notes", ())),
            )
        except (KeyError, TypeError) as error:
            raise CalibrationError(f"not a calibration record ({error})", codes=["calibration_malformed"]) from error

    @cached_property
    def id(self) -> str:
        """SHA-256 of the canonical JSON form."""
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    @cached_property
    def key(self) -> str:
        """Identifies what was measured, not the result: the same device, software and
        shape give the same key, so a cached calibration can be found again."""
        return cache_key(self.device, self.software, self.shape)

    # ---------------------------------------------------------------------- throughput

    @property
    def has_throughput(self) -> bool:
        return len(self.measurements) >= 2

    @cached_property
    def _time_fit(self) -> tuple[float, float, float]:
        if not self.has_throughput:
            raise CalibrationError("no throughput was measured", codes=["too_few_measurements"])
        ordered = sorted(self.measurements, key=lambda m: m.layers)
        slope, intercept, miss = _fit([m.layers for m in ordered], [m.seconds_per_step for m in ordered])
        if slope <= 0:
            raise CalibrationError(
                "step time did not grow with depth; the benchmark was too short or too small to measure",
                codes=["not_linear"],
            )
        return slope, intercept, miss

    @property
    def seconds_per_layer_step(self) -> float:
        """Seconds one extra layer adds to a training step."""
        return self._time_fit[0]

    @property
    def fixed_seconds_per_step(self) -> float:
        """Seconds of a step that do not depend on depth: the embeddings, the output layer,
        the loss and the optimizer's own overhead. Noise can put the fitted value below
        zero on a small or busy machine; it is then taken as zero."""
        return max(0.0, self._time_fit[1])

    @property
    def layer_params(self) -> float:
        """Parameters in one layer of the benchmarked copy."""
        return sorted(self.measurements, key=lambda m: m.layers)[-1].layer_params

    @property
    def head_params(self) -> float:
        """Parameters of the copy's output layer, whose cost is inside the fixed time."""
        return float(self.shape.vocab_size * self.shape.d_model)

    def seconds_per_step(self, body_params: float) -> float:
        """Best-case seconds for one training step of a model whose layers hold
        ``body_params`` parameters in total (E20)."""
        return self.fixed_seconds_per_step + self.seconds_per_layer_step * body_params / self.layer_params

    @property
    def tokens_per_step(self) -> int:
        return self.shape.batch_size * self.shape.seq_len

    def flops_per_second(self, flops_per_param_token: float) -> float:
        """Training speed in the estimator's own unit: FLOPs (as it counts them) per second.

        The constant used to count FLOPs cancels when the same one is used for the
        estimate, so a calibrated estimate does not depend on it."""
        layer_params = sorted(self.measurements, key=lambda m: m.layers)[-1].layer_params
        return flops_per_param_token * layer_params * self.tokens_per_step / self.seconds_per_layer_step

    @property
    def timing_error(self) -> float:
        """Relative uncertainty of the timing: the noisiest measurement plus the largest
        miss of the straight-line fit (zero with only two depths)."""
        return max(m.spread for m in self.measurements) + self._time_fit[2]

    # -------------------------------------------------------------------------- memory

    @property
    def has_memory(self) -> bool:
        measured = [m for m in self.measurements if m.peak_bytes is not None and m.static_bytes is not None]
        return len(measured) >= 2 and len(measured) == len(self.measurements)

    @cached_property
    def _memory_fit(self) -> tuple[float, float, float]:
        if not self.has_memory:
            raise CalibrationError("no memory was measured", codes=["no_memory"])
        ordered = sorted(self.measurements, key=lambda m: m.layers)
        working = [m.peak_bytes - m.static_bytes for m in ordered]  # everything but the copy's parameters
        slope, intercept, miss = _fit([m.layers for m in ordered], working)
        if slope < 0:
            raise CalibrationError("peak memory did not grow with depth", codes=["not_linear"])
        return slope, max(intercept, 0.0), miss

    @property
    def activation_bytes_per_layer(self) -> float:
        """Working memory one extra layer adds, beyond its weights, gradients and optimizer states."""
        return self._memory_fit[0]

    @property
    def fixed_bytes(self) -> float:
        """Working memory that does not depend on depth: embeddings' activations, logits, loss."""
        return self._memory_fit[1]

    @property
    def memory_error(self) -> float:
        return self._memory_fit[2]

    @property
    def held_bytes(self) -> float:
        """The most the allocator held beyond what tensors used, at any benchmarked depth.

        This is an amount, not a share: measured on a GPU, it stays about the same from 2
        layers to 24, because it follows the size of the largest tensors (set by width,
        context and batch size, which the benchmark shares with the real model), not the
        number of layers."""
        gaps = [m.reserved_bytes - m.peak_bytes for m in self.measurements if m.reserved_bytes and m.peak_bytes]
        return max(0.0, max(gaps)) if gaps else 0.0

    # ------------------------------------------------------------------------ matching

    def problems(self, workload: "Workload", hardware: "Hardware") -> tuple[tuple[str, str], ...]:
        """Why this calibration does not apply to ``workload`` on ``hardware`` (E13): pairs
        of (code, message). Empty when it applies."""
        found = []
        for name in Shape.MATCHED:
            measured, wanted = getattr(self.shape, name), getattr(workload, name)
            if measured != wanted:
                found.append(("shape_mismatch", f"{name} was {measured!r} in the benchmark, the workload has {wanted!r}"))
        if self.device != hardware.name:
            found.append(("hardware_mismatch", f"benchmarked on {self.device}, the estimate is for {hardware.name}"))
        return tuple(found)

    def check(self, workload: "Workload", hardware: "Hardware") -> None:
        """Raises ``CalibrationError`` (``shape_mismatch``, ``hardware_mismatch``) unless it applies."""
        found = self.problems(workload, hardware)
        if found:
            raise CalibrationError(
                "this calibration does not apply: " + "; ".join(message for _, message in found),
                codes=list(dict.fromkeys(code for code, _ in found)),
            )


def cache_key(device: str, software: Mapping[str, str], shape: Shape) -> str:
    identity = {"device": device, "software": dict(software), "shape": dataclasses.asdict(shape)}
    return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()


def save_calibration(calibration: Calibration, path: Path) -> None:
    document = {"id": calibration.id, **calibration.to_dict()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8", newline="\n")  # fmt: skip


def load_calibration(path: Path) -> Calibration:
    """Read a calibration. Raises ``CalibrationError(codes=["calibration_modified"])`` if the
    content no longer matches its recorded id: an edited benchmark is not a measurement (E16)."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        stored = document["id"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CalibrationError(f"{path}: not a readable calibration ({error})", codes=["calibration_malformed"]) from error
    calibration = Calibration.from_dict(document)
    if calibration.id != stored:
        raise CalibrationError(f"{path}: content does not match its recorded id", codes=["calibration_modified"])
    return calibration
