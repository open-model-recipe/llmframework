"""VRAM / GPU-hour estimation and size recommendation (SPEC §4, E1–E9).

These tests pin the *shape* of the estimator (formulas, monotonicity, ordering, fail-closed
behaviour), not hardware constants: the device below is synthetic.
"""

import dataclasses

import pytest

from llmframework.errors import ResourceError
from llmframework.estimate import FLOPS_PER_PARAM_TOKEN, GIB, MFU, VERDICTS, Candidate, Hardware, Workload, estimate, recommend

GPU = Hardware("synthetic-24g", vram_gib=24.0, peak_flops=1.0e14)

SMALL = Workload(params=1.0e8, train_tokens=1.0e9, seq_len=1024, batch_size=4, d_model=768, n_layers=12)
SEVEN_B = Workload(params=7.3e9, train_tokens=5.0e7, seq_len=4096, batch_size=1, d_model=4096, n_layers=32)


def variant(workload: Workload, **changes) -> Workload:
    return dataclasses.replace(workload, **changes)


def test_gpu_hours_follow_the_documented_formula():
    """E1: FLOPs = c × N × D; hours = FLOPs / (peak × MFU) / 3600."""
    hours = estimate(SMALL, GPU).gpu_hours
    flops = FLOPS_PER_PARAM_TOKEN["full"] * SMALL.params * SMALL.train_tokens
    assert hours.expected == pytest.approx(flops / (GPU.peak_flops * MFU.expected) / 3600)
    assert hours.low == pytest.approx(flops / (GPU.peak_flops * MFU.high) / 3600)
    assert hours.high == pytest.approx(flops / (GPU.peak_flops * MFU.low) / 3600)


def test_lora_uses_its_own_compute_constant():
    """E1"""
    full = estimate(SMALL, GPU).gpu_hours.expected
    lora = estimate(variant(SMALL, method="lora", trainable_params=1.0e6), GPU).gpu_hours.expected
    assert lora / full == pytest.approx(FLOPS_PER_PARAM_TOKEN["lora"] / FLOPS_PER_PARAM_TOKEN["full"])


def test_moe_compute_counts_active_parameters_but_memory_holds_them_all():
    """E1: only the routed experts cost compute; every expert costs memory."""
    dense = estimate(SMALL, GPU)
    sparse = estimate(variant(SMALL, active_params=SMALL.params / 4), GPU)
    assert sparse.gpu_hours.expected == pytest.approx(dense.gpu_hours.expected / 4)
    assert sparse.breakdown["weights"] == pytest.approx(dense.breakdown["weights"])


def test_an_embedding_table_is_held_in_memory_but_costs_no_compute():
    """E19: looking a token up is not a matrix product."""
    table = 32000 * SMALL.d_model
    plain, untied = estimate(SMALL, GPU), estimate(variant(SMALL, embedding_params=table), GPU)
    assert untied.gpu_hours.expected == pytest.approx(plain.gpu_hours.expected * (SMALL.params - table) / SMALL.params)
    assert untied.vram_gib == plain.vram_gib


@pytest.mark.parametrize("embedding_params", [-1.0, SMALL.params, float("nan")])
def test_an_embedding_table_cannot_be_the_whole_model(embedding_params):
    """E19"""
    with pytest.raises(ValueError, match="embedding_params"):
        estimate(variant(SMALL, embedding_params=embedding_params), GPU)


def test_gpu_hours_scale_with_tokens_and_not_with_device_count():
    """E2: four GPUs finish sooner but burn the same GPU-hours."""
    one = estimate(SMALL, GPU)
    doubled = estimate(variant(SMALL, train_tokens=2 * SMALL.train_tokens), GPU)
    four = estimate(SMALL, dataclasses.replace(GPU, count=4))
    assert doubled.gpu_hours.expected == pytest.approx(2 * one.gpu_hours.expected)
    assert four.gpu_hours.expected == pytest.approx(one.gpu_hours.expected)
    assert one.wall_hours.expected == pytest.approx(one.gpu_hours.expected)
    assert four.wall_hours.expected < one.wall_hours.expected
    assert four.wall_hours.expected >= one.wall_hours.expected / 4, "no better than linear scaling"


@pytest.mark.parametrize("workload", [SMALL, SEVEN_B, variant(SEVEN_B, method="lora", trainable_params=4.0e7)])
def test_every_estimate_is_an_ordered_range(workload):
    """E3"""
    result = estimate(workload, GPU)
    for quantity in (result.vram_gib, result.gpu_hours, result.wall_hours):
        assert 0 < quantity.low <= quantity.expected <= quantity.high
    assert result.verdict in VERDICTS


def test_memory_breakdown_adds_up_and_weights_are_exact():
    """E4"""
    result = estimate(SMALL, GPU)
    assert set(result.breakdown) == {"weights", "gradients", "optimizer", "activations", "overhead"}
    assert result.breakdown["weights"] == pytest.approx(SMALL.params * SMALL.weight_bytes / GIB)
    assert sum(result.breakdown.values()) == pytest.approx(result.vram_gib.expected)


def test_full_finetuning_is_never_estimated_below_weights_gradients_and_optimizer():
    """E4: the part of the estimate that is arithmetic, not heuristic."""
    result = estimate(SEVEN_B, GPU)
    certain = result.breakdown["weights"] + result.breakdown["gradients"] + result.breakdown["optimizer"]
    assert result.breakdown["gradients"] > 0 and result.breakdown["optimizer"] > 0
    assert result.vram_gib.low >= certain


def test_cheaper_methods_need_less_memory():
    """E5"""
    full = estimate(SEVEN_B, GPU).vram_gib.expected
    lora = estimate(variant(SEVEN_B, method="lora", trainable_params=4.0e7), GPU).vram_gib.expected
    qlora = estimate(variant(SEVEN_B, method="qlora", trainable_params=4.0e7), GPU).vram_gib.expected
    assert qlora < lora < full


def test_memory_responds_to_context_batch_and_checkpointing():
    """E6"""
    base = estimate(SMALL, GPU).vram_gib.expected
    assert estimate(variant(SMALL, seq_len=2 * SMALL.seq_len), GPU).vram_gib.expected > base
    assert estimate(variant(SMALL, batch_size=2 * SMALL.batch_size), GPU).vram_gib.expected > base
    assert estimate(variant(SMALL, grad_checkpointing=True), GPU).vram_gib.expected < base


def test_small_job_fits():
    """E7"""
    result = estimate(SMALL, GPU)
    assert result.verdict == "fits"
    assert result.vram_gib.high <= GPU.vram_gib
    assert result.suggestions == ()


def test_job_that_cannot_fit_says_so_and_suggests_what_to_change():
    """E7: 7B full fine-tuning on 24 GiB: the weights alone are ~13.6 GiB before gradients."""
    result = estimate(SEVEN_B, GPU)
    assert result.verdict == "exceeds"
    assert result.vram_gib.low > GPU.vram_gib
    assert result.suggestions, "an 'exceeds' verdict must tell the user what to try"
    assert any("lora" in suggestion.lower() for suggestion in result.suggestions)


def test_estimates_state_their_assumptions():
    """E8: never a bare number."""
    result = estimate(SMALL, GPU)
    text = " ".join(result.assumptions).lower()
    assert result.assumptions and "mfu" in text and "activation" in text


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError):
        estimate(variant(SMALL, method="magic"), GPU)


# ---------------------------------------------------------------------- recommendation

LADDER = [
    Candidate("tiny-20m", 2.0e7, 384, 6),
    Candidate("small-125m", 1.25e8, 768, 12),
    Candidate("base-1b", 1.0e9, 2048, 16),
    Candidate("large-7b", 7.3e9, 4096, 32),
    Candidate("huge-70b", 7.0e10, 8192, 80),
]


def test_base_recommendation_is_the_largest_that_fits():
    """E9: 70B cannot fit 24 GiB by any method; 7B can with a parameter-efficient one."""
    choice = recommend(LADDER, mode="base", dataset_tokens=5.0e7, hardware=GPU, max_gpu_hours=200,
                       seq_len=2048, batch_size=1)  # fmt: skip
    assert choice.candidate.name == "large-7b"
    assert choice.method in ("lora", "qlora")
    assert choice.estimate.verdict != "exceeds"
    assert choice.estimate.gpu_hours.expected <= 200
    assert choice.reasons


def test_a_tighter_budget_picks_a_smaller_model():
    """E9"""
    generous = recommend(LADDER, mode="base", dataset_tokens=5.0e8, hardware=GPU, max_gpu_hours=500,
                         seq_len=2048, batch_size=1)  # fmt: skip
    tight = recommend(LADDER, mode="base", dataset_tokens=5.0e8, hardware=GPU, max_gpu_hours=2,
                      seq_len=2048, batch_size=1)  # fmt: skip
    assert tight.candidate.params < generous.candidate.params
    assert tight.estimate.gpu_hours.expected <= 2


def test_scratch_size_is_limited_by_the_data_available():
    """E9, §4.4: 3e9 tokens at ≥20 tokens per parameter allows at most 150M parameters."""
    choice = recommend(LADDER, mode="scratch", dataset_tokens=3.0e9, hardware=GPU, max_gpu_hours=10_000,
                       seq_len=1024, batch_size=8)  # fmt: skip
    assert choice.candidate.name == "small-125m"
    assert choice.method == "full"


def test_more_data_allows_a_larger_scratch_model():
    """§4.4"""
    small = recommend(LADDER[:3], mode="scratch", dataset_tokens=5.0e8, hardware=GPU, max_gpu_hours=10_000,
                      seq_len=1024, batch_size=8)  # fmt: skip
    large = recommend(LADDER[:3], mode="scratch", dataset_tokens=3.0e9, hardware=GPU, max_gpu_hours=10_000,
                      seq_len=1024, batch_size=8)  # fmt: skip
    assert small.candidate.name == "tiny-20m" and large.candidate.name == "small-125m"


def test_too_little_data_for_scratch_is_an_error_not_a_guess():
    """E9: 1e6 tokens cannot train even the smallest rung; the tool says so."""
    with pytest.raises(ResourceError) as caught:
        recommend(LADDER, mode="scratch", dataset_tokens=1.0e6, hardware=GPU, max_gpu_hours=10_000,
                  seq_len=1024, batch_size=8)  # fmt: skip
    assert "insufficient_data" in caught.value.codes


def test_nothing_fitting_is_an_error():
    """E9"""
    with pytest.raises(ResourceError) as caught:
        recommend(LADDER[-1:], mode="base", dataset_tokens=5.0e7, hardware=GPU, max_gpu_hours=200,
                  seq_len=2048, batch_size=1)  # fmt: skip
    assert "insufficient_vram" in caught.value.codes


def test_budget_too_small_for_anything_is_an_error():
    """E9"""
    with pytest.raises(ResourceError) as caught:
        recommend(LADDER, mode="base", dataset_tokens=5.0e10, hardware=GPU, max_gpu_hours=0.001,
                  seq_len=2048, batch_size=1)  # fmt: skip
    assert "insufficient_budget" in caught.value.codes


def test_a_budget_that_only_covers_the_expected_cost_comes_with_a_warning():
    """E18: 7B QLoRA on 5e7 tokens is about 12 GPU-hours expected, 20 at the upper bound."""
    tight = recommend(LADDER, mode="base", dataset_tokens=5.0e7, hardware=GPU, max_gpu_hours=15,
                      seq_len=2048, batch_size=1)  # fmt: skip
    roomy = recommend(LADDER, mode="base", dataset_tokens=5.0e7, hardware=GPU, max_gpu_hours=200,
                      seq_len=2048, batch_size=1)  # fmt: skip
    assert tight.candidate.name == roomy.candidate.name == "large-7b"
    assert tight.estimate.gpu_hours.expected <= 15 < tight.estimate.gpu_hours.high
    assert any(reason.startswith("warning:") for reason in tight.reasons)
    assert not any(reason.startswith("warning:") for reason in roomy.reasons)
