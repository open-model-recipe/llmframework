"""Calibrating the estimator from a short benchmark (SPEC §4.5, E10–E17).

These tests feed the estimator synthetic measurements with a known truth, so they need
no training library and no GPU. The benchmark itself is exercised in test_benchmark.py.
"""

import dataclasses
import json

import pytest

from llmframework import estimate as estimator
from llmframework.calibrate import Calibration, Measurement, Shape, load_calibration, save_calibration
from llmframework.errors import CalibrationError
from llmframework.estimate import FLOPS_PER_PARAM_TOKEN, GIB, Candidate, Hardware, Workload, estimate, recommend

GPU = Hardware("synthetic-24g", vram_gib=24.0, peak_flops=1.0e14)
UNRATED = Hardware("synthetic-24g", vram_gib=24.0, peak_flops=None)  # nobody looked up its FLOP/s
SMALL = Workload(params=1.0e8, train_tokens=1.0e9, seq_len=1024, batch_size=4, d_model=768, n_layers=12)

# The truth the synthetic benchmark was "measured" from.
LAYER_PARAMS = 7.0e6
SECONDS_PER_LAYER = 0.010
FIXED_SECONDS = 0.004
BYTES_PER_LAYER = 0.125 * GIB
FIXED_BYTES = 0.5 * GIB


def shape_of(workload: Workload) -> Shape:
    return Shape(workload.d_model, workload.seq_len, workload.batch_size, workload.method,
                 workload.grad_checkpointing, workload.weight_bytes, n_heads=12, vocab_size=32000)  # fmt: skip


def measured(layers, *, spread=0.02, memory=True, time_error=0.0, per_layer=BYTES_PER_LAYER) -> Measurement:
    static = layers * LAYER_PARAMS * 8 + 1.0e8
    peak = static + FIXED_BYTES + layers * per_layer
    return Measurement(
        layers=layers,
        seconds_per_step=(FIXED_SECONDS + layers * SECONDS_PER_LAYER) * (1 + time_error),
        spread=spread,
        steps=12,
        layer_params=LAYER_PARAMS,
        peak_bytes=peak if memory else None,
        reserved_bytes=peak * 1.08 if memory else None,
        static_bytes=static if memory else None,
    )


def calibration(workload=SMALL, depths=(2, 4, 6), device=GPU.name, **options) -> Calibration:
    return Calibration(
        device=device,
        software={"torch": "2.16.0", "cuda": "12.8"},
        shape=shape_of(workload),
        measurements=tuple(measured(depth, **options) for depth in depths),
        created="2026-12-20T12:00:00Z",
    )


HEAD_PARAMS = 32000 * SMALL.d_model  # the benchmarked copy's output layer: its cost is in FIXED_SECONDS
SPREAD = 0.02  # timing noise of the synthetic benchmark unless a test says otherwise


def best_case_hours(workload: Workload) -> float:
    """Hours if every step ran exactly as fast as the benchmark's (E20)."""
    steps = workload.train_tokens / (workload.batch_size * workload.seq_len)
    layers_worth = (workload.params - HEAD_PARAMS) / LAYER_PARAMS
    return steps * (FIXED_SECONDS + layers_worth * SECONDS_PER_LAYER) / 3600


def lowest_hours(workload: Workload) -> float:
    """The low end of the range: the best case, less the benchmark's timing noise (E12)."""
    return best_case_hours(workload) / (1 + SPREAD)


def test_measured_speed_replaces_the_rated_peak_and_the_mfu_guess():
    """E10: the device's rated FLOP/s and the MFU range play no part in a calibrated estimate."""
    hours = estimate(SMALL, GPU, calibration=calibration()).gpu_hours
    assert hours.low == pytest.approx(lowest_hours(SMALL))
    assert hours.expected == pytest.approx(best_case_hours(SMALL) * 1.10)
    unrated = estimate(SMALL, UNRATED, calibration=calibration()).gpu_hours
    slow_guess = estimate(SMALL, GPU, estimator.Range(0.01, 0.02, 0.03), calibration=calibration()).gpu_hours
    assert unrated == hours == slow_guess


def test_an_unrated_device_needs_a_calibration():
    """E10: without either a rated peak or a measurement there is nothing to estimate from."""
    with pytest.raises(ValueError):
        estimate(SMALL, UNRATED)


def test_the_lora_compute_heuristic_cancels_out_of_a_calibrated_estimate(monkeypatch):
    """E10: the same constant counts FLOPs in the benchmark and in the estimate."""
    lora = dataclasses.replace(SMALL, method="lora", trainable_params=1.0e6)
    before = estimate(lora, GPU, calibration=calibration(lora)).gpu_hours
    monkeypatch.setitem(estimator.FLOPS_PER_PARAM_TOKEN, "lora", 99.0)
    assert estimate(lora, GPU, calibration=calibration(lora)).gpu_hours == before
    assert FLOPS_PER_PARAM_TOKEN["lora"] == 99.0


def test_measured_memory_replaces_the_activation_placeholder():
    """E11: one layer's working memory times the real depth; parameters stay arithmetic."""
    analytic = estimate(SMALL, GPU)
    result = estimate(SMALL, GPU, calibration=calibration())
    assert result.breakdown["activations"] == pytest.approx(SMALL.n_layers * BYTES_PER_LAYER * 1.05 / GIB)
    for exact in ("weights", "gradients", "optimizer"):
        assert result.breakdown[exact] == analytic.breakdown[exact]
    assert result.breakdown["overhead"] > FIXED_BYTES / GIB, "fixed memory, runtime and fragmentation"
    assert sum(result.breakdown.values()) == pytest.approx(result.vram_gib.expected)
    certain = sum(result.breakdown[exact] for exact in ("weights", "gradients", "optimizer"))
    assert result.vram_gib.low >= certain


def test_time_that_does_not_depend_on_depth_is_counted_once_not_per_layer():
    """E20: the output layer and the loss are in the measured fixed time, not scaled as layers."""
    hours = estimate(SMALL, GPU, calibration=calibration(spread=0.0)).gpu_hours
    steps = SMALL.train_tokens / (SMALL.batch_size * SMALL.seq_len)
    as_layers_only = steps * SECONDS_PER_LAYER * SMALL.params / LAYER_PARAMS / 3600
    assert hours.low == pytest.approx(best_case_hours(SMALL))
    assert hours.low < as_layers_only, "charging the output layer as if it were layers over-estimates"


def test_a_small_model_is_not_charged_for_its_vocabulary_as_if_it_were_depth():
    """E19, E20: with a narrow model most parameters are embeddings; time still follows depth."""
    table = 32000 * 128
    tiny = Workload(params=2 * table + 4 * 2.0e5, embedding_params=table, train_tokens=1.0e6, seq_len=64,
                    batch_size=8, d_model=128, n_layers=4)  # fmt: skip
    record = Calibration(
        device=GPU.name, software={"torch": "2.16.0"}, shape=shape_of(tiny),
        measurements=tuple(Measurement(layers, 0.050 + layers * 0.002, 0.0, 12, 2.0e5) for layers in (2, 4)),
    )  # fmt: skip
    steps = tiny.train_tokens / (tiny.batch_size * tiny.seq_len)
    assert estimate(tiny, GPU, calibration=record).gpu_hours.low == pytest.approx(steps * (0.050 + 4 * 0.002) / 3600)


def test_memory_the_allocator_holds_is_an_amount_not_a_share_of_the_model():
    """E11: measured on a GPU, it stayed the same from 2 layers to 24."""
    held = max(measured(depth).reserved_bytes - measured(depth).peak_bytes for depth in (2, 4, 6))
    shallow = estimate(SMALL, GPU, calibration=calibration())
    deep = estimate(dataclasses.replace(SMALL, n_layers=96, params=7.0e8), GPU, calibration=calibration())
    assert calibration().held_bytes == pytest.approx(held)
    assert deep.breakdown["overhead"] == pytest.approx(shallow.breakdown["overhead"])
    assert shallow.breakdown["overhead"] == pytest.approx((FIXED_BYTES + held) / GIB + estimator.RUNTIME_GIB.expected)


def test_a_calibrated_estimate_is_still_a_range_and_no_narrower_than_the_noise():
    """E12: a noisy benchmark gives a wider answer, never false precision."""
    steady = estimate(SMALL, GPU, calibration=calibration(spread=0.02))
    noisy = estimate(SMALL, GPU, calibration=calibration(spread=0.40))
    for result in (steady, noisy):
        for quantity in (result.vram_gib, result.gpu_hours, result.wall_hours):
            assert 0 < quantity.low <= quantity.expected <= quantity.high
    assert noisy.gpu_hours.high / noisy.gpu_hours.low >= 1.40
    assert noisy.gpu_hours.high > steady.gpu_hours.high
    assert noisy.gpu_hours.low < steady.gpu_hours.low, "noise cuts both ways: the benchmark may have been slow"
    assert noisy.gpu_hours.expected == steady.gpu_hours.expected


def test_measurements_off_the_straight_line_widen_the_range():
    """E12: the third depth checks the linear extrapolation; a miss is added to the error."""
    straight = calibration()
    bent = Calibration(
        straight.device, straight.software, straight.shape,
        (measured(2), measured(4, time_error=0.20), measured(6)),
    )  # fmt: skip
    assert straight.timing_error == pytest.approx(0.02)
    assert bent.timing_error > 0.10
    assert estimate(SMALL, GPU, calibration=bent).gpu_hours.high > estimate(SMALL, GPU, calibration=straight).gpu_hours.high


@pytest.mark.parametrize(
    "change",
    [
        {"seq_len": 2048},
        {"batch_size": 8},
        {"d_model": 1024},
        {"method": "lora"},
        {"grad_checkpointing": True},
        {"weight_bytes": 4.0},
    ],
)
def test_a_calibration_for_another_shape_is_refused(change):
    """E13: a benchmark says nothing about a workload it did not run."""
    with pytest.raises(CalibrationError) as caught:
        estimate(dataclasses.replace(SMALL, **change), GPU, calibration=calibration())
    assert caught.value.codes == ("shape_mismatch",)


def test_a_calibration_from_another_device_is_refused():
    """E13"""
    with pytest.raises(CalibrationError) as caught:
        estimate(SMALL, GPU, calibration=calibration(device="some-other-gpu"))
    assert caught.value.codes == ("hardware_mismatch",)


def test_depth_and_data_size_may_differ_from_the_benchmark():
    """E13: depth is what the benchmark extrapolates, and tokens only scale the total."""
    deeper = dataclasses.replace(SMALL, n_layers=48, params=4.0e8, train_tokens=5.0e9)
    result = estimate(deeper, GPU, calibration=calibration())
    assert result.gpu_hours.low == pytest.approx(lowest_hours(deeper))
    assert result.breakdown["activations"] == pytest.approx(48 * BYTES_PER_LAYER * 1.05 / GIB)


def test_every_estimate_says_what_it_is_based_on():
    """E14, E8"""
    analytic = estimate(SMALL, GPU)
    calibrated = estimate(SMALL, GPU, calibration=calibration())
    assert analytic.basis == "analytic" and calibrated.basis == "calibrated"
    text = " ".join(calibrated.assumptions).lower()
    for expected in ("benchmark", GPU.name, "2026-12-20", "2, 4, 6 layers", "activation"):
        assert expected in text
    assert "mfu" not in text and "placeholder" not in text
    assert "mfu" in " ".join(analytic.assumptions).lower()


def test_running_out_of_memory_in_the_benchmark_settles_the_verdict():
    """E15: the workload looks small on paper, but a shallower copy already did not fit."""
    assert estimate(SMALL, GPU).verdict == "fits"
    ran_out = Calibration(GPU.name, {"torch": "2.16.0"}, shape_of(SMALL), (measured(2),), exceeded_at=4)
    result = estimate(SMALL, GPU, calibration=ran_out)
    assert result.verdict == "exceeds" and result.basis == "calibrated"
    assert result.suggestions
    assert "ran out of memory at 4 layers" in " ".join(result.assumptions)


def test_a_benchmark_that_measured_nothing_is_not_a_calibration():
    """E15: one depth is only usable as evidence of running out of memory."""
    with pytest.raises(CalibrationError) as caught:
        Calibration(GPU.name, {}, shape_of(SMALL), (measured(2),))
    assert "too_few_measurements" in caught.value.codes
    with pytest.raises(CalibrationError) as caught:
        Calibration(GPU.name, {}, shape_of(SMALL), (measured(2), measured(2)))
    assert "invalid_measurements" in caught.value.codes


def test_step_time_that_does_not_grow_with_depth_is_rejected():
    """E12: a benchmark too short to see the model is not extrapolated."""
    flat = Calibration(
        GPU.name, {}, shape_of(SMALL),
        tuple(dataclasses.replace(measured(depth), seconds_per_step=0.05) for depth in (2, 4, 6)),
    )  # fmt: skip
    with pytest.raises(CalibrationError) as caught:
        estimate(SMALL, GPU, calibration=flat)
    assert "not_linear" in caught.value.codes


def test_a_calibration_survives_a_round_trip_and_an_edited_one_is_rejected(tmp_path):
    """E16: a benchmark result that was edited by hand is not a measurement."""
    original = calibration()
    path = tmp_path / "calibration.json"
    save_calibration(original, path)
    loaded = load_calibration(path)
    assert loaded.id == original.id
    assert estimate(SMALL, GPU, calibration=loaded) == estimate(SMALL, GPU, calibration=original)

    document = json.loads(path.read_text(encoding="utf-8"))
    document["measurements"][0]["seconds_per_step"] /= 10  # ten times faster, on paper
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CalibrationError) as caught:
        load_calibration(path)
    assert "calibration_modified" in caught.value.codes


def test_the_same_benchmark_has_the_same_cache_key_whatever_it_measured():
    assert calibration(spread=0.02).key == calibration(spread=0.30).key
    assert calibration().key != calibration(device="some-other-gpu").key
    assert calibration().id != calibration(spread=0.30).id


def test_a_cpu_benchmark_calibrates_speed_and_leaves_memory_analytic():
    """E11, E14: where the device cannot report memory, the estimate says so."""
    result = estimate(SMALL, GPU, calibration=calibration(memory=False))
    analytic = estimate(SMALL, GPU)
    assert result.basis == "calibrated"
    assert result.vram_gib == analytic.vram_gib
    assert result.gpu_hours.low == pytest.approx(lowest_hours(SMALL))
    assert "does not report memory" in " ".join(result.assumptions)


# ---------------------------------------------------------------------- recommendation

LADDER = [
    Candidate("small-125m", 1.25e8, 768, 12),
    Candidate("base-1b", 1.0e9, 2048, 16),
    Candidate("large-7b", 7.3e9, 4096, 32),
]
CRITERIA = dict(mode="base", dataset_tokens=5.0e7, max_gpu_hours=200, seq_len=2048, batch_size=1)


def workload_for(candidate: Candidate, method: str) -> Workload:
    return Workload(candidate.params, 5.0e7, 2048, 1, candidate.d_model, candidate.n_layers, method=method)


def test_a_recommendation_uses_the_calibration_that_applies():
    """E17"""
    analytic = recommend(LADDER, hardware=GPU, **CRITERIA)
    assert (analytic.candidate.name, analytic.method, analytic.estimate.basis) == ("large-7b", "qlora", "analytic")
    mild = calibration(workload_for(LADDER[2], "qlora"), per_layer=0.1 * GIB)
    choice = recommend(LADDER, hardware=GPU, calibrations=[mild], **CRITERIA)
    assert (choice.candidate.name, choice.method, choice.estimate.basis) == ("large-7b", "qlora", "calibrated")


def test_a_measurement_can_overturn_the_analytic_pick():
    """E17, E9: the benchmark shows the 7B option needs far more than the constants assumed."""
    heavy = calibration(workload_for(LADDER[2], "qlora"), per_layer=1.0 * GIB)  # 32 layers: 32 GiB
    choice = recommend(LADDER, hardware=GPU, calibrations=[heavy], **CRITERIA)
    assert choice.candidate.name == "base-1b"
    assert choice.estimate.verdict == "fits"
