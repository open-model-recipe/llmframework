"""Runs the calibration benchmark. Needs PyTorch: ``pip install llmframework[bench]``.

Spec: ``docs/SPEC.md`` §4.5.

This is the only module in the core package that imports a training library, and it does
so inside its functions, so importing ``llmframework`` never requires PyTorch. What it
measures is turned into numbers by ``llmframework.calibrate``, which is pure.

The benchmarked model is a generic pre-norm transformer with random weights: causal
self-attention and a GELU MLP, at the workload's width, context length, batch size and
method. It is *not* the real architecture, which is why calibrated estimates carry an
extrapolation margin, and why the real-model probe before training is still the final check.
"""

from __future__ import annotations

import ctypes
import datetime
import gc
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from llmframework.calibrate import Calibration, Measurement, Shape, cache_key, load_calibration, save_calibration
from llmframework.devices import device_problem
from llmframework.errors import CalibrationError
from llmframework.estimate import Candidate, Hardware, Recommendation, Workload, recommend

DEFAULT_DEPTHS = (2, 4, 6)  # the third depth checks that cost really is linear in depth
MIN_STEPS = 2  # fewer measured steps than this at a depth is not a measurement


def _torch():
    try:
        import torch
    except ImportError:
        raise CalibrationError(
            "the benchmark needs PyTorch: pip install 'llmframework[bench]'", codes=["benchmark_unavailable"]
        ) from None
    return torch


def _device(device: str | None) -> Any:
    torch = _torch()
    return torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))


def software() -> dict[str, str]:
    """The versions a measurement depends on. A calibration is only reused under the same ones."""
    torch = _torch()
    versions = {"torch": torch.__version__.split("+")[0], "python": platform.python_version()}
    if torch.cuda.is_available():
        versions["cuda"] = str(torch.version.cuda)
    return versions


def detect_hardware(device: str | None = None) -> Hardware:
    """The device the benchmark would run on. ``peak_flops`` is left unset: the benchmark
    measures the speed, so the rated figure is not needed."""
    torch = _torch()
    target = _device(device)
    if target.type == "cuda":
        index = target.index if target.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        return Hardware(properties.name, properties.total_memory / 1024**3, None, torch.cuda.device_count())
    return Hardware(f"cpu ({platform.processor() or platform.machine()})", _system_memory_gib(), None, 1)


def _system_memory_gib() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (AttributeError, ValueError, OSError):
        pass
    try:  # Windows

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "extended")
            ]

        status = Status(length=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total / 1024**3
    except (AttributeError, OSError):
        pass
    raise CalibrationError("cannot tell how much memory this machine has; pass `hardware`", codes=["unknown_hardware"])


def _is_out_of_memory(error: BaseException, torch: Any) -> bool:
    kinds = tuple(
        kind for kind in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)) if kind
    )
    text = str(error).lower()
    return isinstance(error, (MemoryError, *kinds)) or "out of memory" in text or "not enough memory" in text


# --------------------------------------------------------------------------- the model


def _build(shape: Shape, layers: int, torch: Any, half: bool) -> tuple[Any, float]:
    """The shallow copy and the number of parameters a token passes through per layer."""
    nn, functional = torch.nn, torch.nn.functional
    adapters = shape.method in ("lora", "qlora")
    dtype = torch.bfloat16 if half else torch.float32

    class Linear(nn.Module):
        """A linear layer; with adapters, the weight is frozen and a low-rank update is trained."""

        def __init__(self, inputs: int, outputs: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(outputs, inputs, dtype=dtype) * 0.02, requires_grad=not adapters)
            if adapters:
                self.down = nn.Parameter(torch.randn(shape.lora_rank, inputs) * 0.02)
                self.up = nn.Parameter(torch.zeros(outputs, shape.lora_rank))

        def forward(self, x: Any) -> Any:
            out = functional.linear(x, self.weight)
            if adapters:
                update = functional.linear(functional.linear(x.to(self.down.dtype), self.down), self.up)
                out = out + update.to(out.dtype)
            return out

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d, hidden = shape.d_model, int(shape.d_model * shape.mlp_ratio)
            self.norm1, self.norm2 = nn.LayerNorm(d, dtype=dtype), nn.LayerNorm(d, dtype=dtype)
            self.qkv, self.proj = Linear(d, 3 * d), Linear(d, d)
            self.expand, self.contract = Linear(d, hidden), Linear(hidden, d)

        def forward(self, x: Any) -> Any:
            batch, length, d = x.shape
            q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, shape.n_heads, d // shape.n_heads).unbind(2)
            attended = functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            )
            x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, d))
            return x + self.contract(functional.gelu(self.expand(self.norm2(x))))

    class Copy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(shape.vocab_size, shape.d_model, dtype=dtype)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.norm = nn.LayerNorm(shape.d_model, dtype=dtype)
            self.head = nn.Linear(shape.d_model, shape.vocab_size, bias=False, dtype=dtype)
            if adapters:
                for module in (self.embed, self.norm, self.head):
                    module.requires_grad_(False)
                for block in self.blocks:
                    block.norm1.requires_grad_(False)
                    block.norm2.requires_grad_(False)

        def forward(self, tokens: Any) -> Any:
            x = self.embed(tokens)
            for block in self.blocks:
                if shape.grad_checkpointing:
                    x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
            logits = self.head(self.norm(x)).float()
            return functional.cross_entropy(logits[:, :-1].reshape(-1, shape.vocab_size), tokens[:, 1:].reshape(-1))

    model = Copy()
    layer_params = float(sum(p.numel() for p in model.blocks[0].parameters()))
    return model, layer_params


def _static_bytes(model: Any) -> float:
    """Memory the copy's parameters account for: weights, plus a gradient and two AdamW
    states for each trainable one. Subtracted from the peak to leave the working memory."""
    total = 0.0
    for parameter in model.parameters():
        size = parameter.numel() * parameter.element_size()
        total += size * (4 if parameter.requires_grad else 1)
    return total


def _measure(
    shape: Shape, layers: int, *, steps: int, warmup: int, seconds: float, device: Any, clock: Callable[[], float]
) -> Measurement:
    torch = _torch()
    cuda = device.type == "cuda"
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    model, layer_params = _build(shape, layers, torch, half=cuda and shape.weight_bytes == 2)
    model = model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    tokens = torch.randint(0, shape.vocab_size, (shape.batch_size, shape.seq_len), generator=generator).to(device)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    times: list[float] = []
    deadline = clock() + seconds
    for step in range(warmup + steps):
        started = clock()
        optimizer.zero_grad(set_to_none=True)
        model(tokens).backward()
        optimizer.step()
        if cuda:
            torch.cuda.synchronize(device)
        finished = clock()
        if step >= warmup:
            times.append(finished - started)
        if finished > deadline and (len(times) >= MIN_STEPS or finished > deadline + seconds):
            break  # out of time: stop once there is a measurement, or give up at twice the budget
    if len(times) < MIN_STEPS:
        raise CalibrationError(
            f"only {len(times)} steps fitted in {seconds:.0f}s at {layers} layers; raise the time limit",
            codes=["benchmark_too_slow"],
        )

    # The fastest step, not the average: interference from other work only ever slows a
    # step down, so the minimum is the repeatable figure. How far the typical step was from
    # it is kept as the spread, and widens the estimate.
    fastest = min(times)
    spread = (statistics.median(times) - fastest) / fastest
    memory = {}
    if cuda:
        memory = {
            "peak_bytes": float(torch.cuda.max_memory_allocated(device)),
            "reserved_bytes": float(torch.cuda.max_memory_reserved(device)),
            "static_bytes": _static_bytes(model),
        }
    return Measurement(layers, fastest, spread, len(times), layer_params, **memory)


# ----------------------------------------------------------------------------- running


def shape_of(workload: Workload, *, n_heads: int | None = None, vocab_size: int = 32_000, lora_rank: int = 16) -> Shape:
    """The benchmark shape for a workload. Heads default to one per 64 dimensions."""
    heads = n_heads or max(1, workload.d_model // 64)
    while workload.d_model % heads:
        heads -= 1
    return Shape(
        d_model=workload.d_model, seq_len=workload.seq_len, batch_size=workload.batch_size, method=workload.method,
        grad_checkpointing=workload.grad_checkpointing, weight_bytes=workload.weight_bytes,
        n_heads=heads, vocab_size=vocab_size, lora_rank=lora_rank,
    )  # fmt: skip


def run(
    workload: Workload,
    hardware: Hardware | None = None,
    *,
    depths: Sequence[int] = DEFAULT_DEPTHS,
    steps: int = 12,
    warmup: int = 3,
    time_limit: float = 60.0,
    n_heads: int | None = None,
    vocab_size: int = 32_000,
    lora_rank: int = 16,
    device: str | None = None,
    cache_dir: Path | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Calibration:
    """Benchmark a shallow copy of ``workload`` and return the calibration.

    Depths are tried smallest first, so running out of memory costs as little as possible;
    it is recorded as a result (``exceeded_at``), not raised. ``time_limit`` is the budget
    for the whole benchmark in seconds, shared equally between depths.

    With ``cache_dir``, a calibration for the same device, software and shape is reused,
    and a new one is saved there.
    """
    torch = _torch()
    target = _device(device)
    problem = device_problem(torch, target)
    if problem is not None:  # a GPU that is present but cannot run this PyTorch build
        raise CalibrationError(problem, codes=["device_unusable"])
    hardware = hardware or detect_hardware(device)
    shape = shape_of(workload, n_heads=n_heads, vocab_size=vocab_size, lora_rank=lora_rank)
    depths = sorted({min(int(depth), workload.n_layers) for depth in depths if depth >= 1})
    if len(depths) < 2:
        raise ValueError("the benchmark needs at least two different depths, none deeper than the model")
    versions = software()

    cached = Path(cache_dir) / f"{cache_key(hardware.name, versions, shape)}.json" if cache_dir else None
    if cached is not None and cached.is_file():
        try:
            return load_calibration(cached)
        except CalibrationError:
            pass  # unreadable or edited: measure again and replace it

    notes = [f"benchmarked a generic transformer with random weights, not the real architecture ({target.type})"]
    if shape.method == "qlora":
        notes.append("QLoRA was benchmarked as LoRA: the cost of 4-bit weights is not in the measured speed")
    if target.type != "cuda":
        notes.append("run on a CPU in 32-bit floats: speed was measured, memory was not")
    elif shape.weight_bytes not in (2, 4):
        notes.append(f"weights of {shape.weight_bytes:g} bytes were benchmarked as 32-bit floats")

    measurements: list[Measurement] = []
    exceeded_at = None
    for depth in depths:
        try:
            measurements.append(
                _measure(shape, depth, steps=steps, warmup=warmup, seconds=time_limit / len(depths),
                         device=target, clock=clock)  # fmt: skip
            )
        except (RuntimeError, MemoryError) as error:
            if not _is_out_of_memory(error, torch):
                raise
            exceeded_at = depth  # a result, not a failure: the full model is at least this deep
        finally:
            gc.collect()
            if target.type == "cuda":
                torch.cuda.empty_cache()
        if exceeded_at is not None:
            break

    calibration = Calibration(
        device=hardware.name,
        software=versions,
        shape=shape,
        measurements=tuple(measurements),
        exceeded_at=exceeded_at,
        created=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        notes=tuple(notes),
    )
    if cached is not None:
        save_calibration(calibration, cached)
    return calibration


def recommend_calibrated(
    candidates: Sequence[Candidate],
    *,
    hardware: Hardware,
    runner: Callable[[Workload, Hardware], Calibration] = run,
    max_benchmarks: int = 4,
    **criteria: Any,
) -> tuple[Recommendation, tuple[Calibration, ...]]:
    """``estimate.recommend``, with the winning option benchmarked (E17).

    Benchmarking the whole ladder would be slow, so only the option the estimator picks is
    measured, and the choice is made again with that measurement. If the measurement
    changes the pick, the new one is benchmarked in turn, up to ``max_benchmarks`` times.
    Returns the recommendation and the calibrations made; the recommendation's estimate is
    calibrated unless the limit was reached first.
    """
    calibrations: list[Calibration] = []
    choice = recommend(candidates, hardware=hardware, **criteria)
    for _ in range(max_benchmarks):
        if choice.estimate.basis == "calibrated":
            break
        workload = Workload(
            params=choice.candidate.params,
            train_tokens=criteria["dataset_tokens"] * criteria.get("epochs", 1.0),
            seq_len=criteria["seq_len"],
            batch_size=criteria["batch_size"],
            d_model=choice.candidate.d_model,
            n_layers=choice.candidate.n_layers,
            method=choice.method,
        )
        calibrations.append(runner(workload, hardware))
        choice = recommend(candidates, hardware=hardware, calibrations=calibrations, **criteria)
    return choice, tuple(calibrations)
