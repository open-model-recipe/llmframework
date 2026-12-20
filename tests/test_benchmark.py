"""The benchmark that produces a calibration (SPEC §4.5). Needs PyTorch; runs on a CPU.

A CPU run measures speed but not memory, so the memory path is covered with synthetic
measurements in test_calibrate.py, not here.
"""

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from llmframework import benchmark  # noqa: E402
from llmframework.calibrate import Calibration, Measurement  # noqa: E402
from llmframework.estimate import Candidate, Hardware, Workload, estimate  # noqa: E402

CPU = Hardware("test-cpu", vram_gib=8.0, peak_flops=None)
TINY = Workload(params=5.0e6, train_tokens=1.0e7, seq_len=64, batch_size=4, d_model=128, n_layers=8, weight_bytes=4.0)
QUICK = dict(depths=(1, 4, 8), steps=5, warmup=1, time_limit=60, device="cpu", vocab_size=1000)


@pytest.mark.parametrize(
    "method, checkpointing", [("full", False), ("full", True), ("lora", False), ("qlora", True)]
)
def test_benchmark_measures_every_depth_and_calibrates_an_estimate(method, checkpointing):
    workload = dataclasses.replace(TINY, method=method, grad_checkpointing=checkpointing)
    calibration = benchmark.run(workload, CPU, **QUICK)
    assert [m.layers for m in calibration.measurements] == [1, 4, 8]
    assert all(m.steps >= 2 and m.seconds_per_step > 0 for m in calibration.measurements)
    assert calibration.exceeded_at is None
    assert calibration.has_throughput and not calibration.has_memory, "a CPU run cannot report memory"
    assert calibration.seconds_per_layer_step > 0, "eight layers must take longer than one"

    result = estimate(workload, CPU, calibration=calibration)
    assert result.basis == "calibrated"
    assert 0 < result.gpu_hours.low <= result.gpu_hours.expected <= result.gpu_hours.high
    notes = " ".join(result.assumptions)
    assert "not the real architecture" in notes
    assert ("benchmarked as LoRA" in notes) == (method == "qlora")


def test_lora_trains_only_the_adapters():
    """The copy must freeze what LoRA freezes, or it measures the wrong workload."""
    shape = benchmark.shape_of(dataclasses.replace(TINY, method="lora"), vocab_size=1000)
    model, _ = benchmark._build(shape, 2, torch, half=False)
    trainable = {name.rsplit(".", 1)[-1] for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"down", "up"}
    full, _ = benchmark._build(benchmark.shape_of(TINY, vocab_size=1000), 2, torch, half=False)
    assert all(p.requires_grad for p in full.parameters())


def test_depths_never_exceed_the_model():
    shallow = dataclasses.replace(TINY, n_layers=3)
    calibration = benchmark.run(shallow, CPU, **{**QUICK, "depths": (1, 4, 8), "steps": 2})
    assert [m.layers for m in calibration.measurements] == [1, 3]
    with pytest.raises(ValueError):
        benchmark.run(dataclasses.replace(TINY, n_layers=1), CPU, **QUICK)


def test_running_out_of_memory_is_a_result_not_a_crash(monkeypatch):
    """E15: depths run smallest first; the failure is recorded and the benchmark stops."""
    real = benchmark._measure
    tried = []

    def measure(shape, layers, **options):
        tried.append(layers)
        if layers >= 4:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(shape, layers, **options)

    monkeypatch.setattr(benchmark, "_measure", measure)
    calibration = benchmark.run(TINY, CPU, **QUICK)
    assert tried == [1, 4]
    assert calibration.exceeded_at == 4 and len(calibration.measurements) == 1
    rated = dataclasses.replace(CPU, peak_flops=1.0e11)
    assert estimate(TINY, rated, calibration=calibration).verdict == "exceeds"


def test_other_failures_are_not_mistaken_for_running_out_of_memory(monkeypatch):
    def broken(shape, layers, **options):
        raise RuntimeError("shape mismatch in the copy")

    monkeypatch.setattr(benchmark, "_measure", broken)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        benchmark.run(TINY, CPU, **QUICK)


def test_a_cached_calibration_is_reused_and_an_edited_one_is_measured_again(tmp_path, monkeypatch):
    first = benchmark.run(TINY, CPU, cache_dir=tmp_path, **QUICK)
    (cached,) = tmp_path.glob("*.json")
    assert cached.stem == first.key

    calls = []
    real = benchmark._measure
    monkeypatch.setattr(benchmark, "_measure", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert benchmark.run(TINY, CPU, cache_dir=tmp_path, **QUICK).id == first.id
    assert calls == [], "nothing was measured the second time"

    cached.write_text(cached.read_text(encoding="utf-8").replace('"steps": 5', '"steps": 500'), encoding="utf-8")
    benchmark.run(TINY, CPU, cache_dir=tmp_path, **QUICK)
    assert len(calls) == 3, "an edited cache entry is not trusted"


def test_only_the_recommended_option_is_benchmarked():
    """E17: the ladder is not benchmarked rung by rung."""
    ladder = [Candidate("small", 1.0e7, 128, 4), Candidate("large", 5.0e7, 256, 8)]
    asked = []

    def runner(workload: Workload, hardware: Hardware) -> Calibration:
        asked.append((workload.d_model, workload.method))
        shape = benchmark.shape_of(workload)
        return Calibration(
            hardware.name, {"torch": "test"}, shape,
            tuple(Measurement(depth, 0.01 * depth, 0.05, 5, 1.0e6) for depth in (2, 4)),
        )  # fmt: skip

    rated = Hardware("test-gpu", vram_gib=24.0, peak_flops=1.0e13)
    choice, calibrations = benchmark.recommend_calibrated(
        ladder, hardware=rated, runner=runner, mode="base", dataset_tokens=1.0e7, max_gpu_hours=1000,
        seq_len=64, batch_size=4,
    )  # fmt: skip
    assert choice.candidate.name == "large" and choice.estimate.basis == "calibrated"
    assert asked == [(256, "full")] and len(calibrations) == 1


def test_this_machine_can_be_described():
    hardware = benchmark.detect_hardware("cpu")
    assert hardware.name.startswith("cpu") and hardware.vram_gib > 0 and hardware.peak_flops is None
    assert set(benchmark.software()) >= {"torch", "python"}
