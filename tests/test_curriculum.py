"""Context-stage ordering in a curriculum (SPEC §10.4, C1–C6)."""

import pytest

from llmframework.errors import ScheduleError
from llmframework.stages import next_stage, validate_curriculum

MAX_POSITIONS = 65536


def stage(name: str, max_seq_len: int, **extra) -> dict:
    return {
        "name": name,
        "kind": "context_extension",
        "max_seq_len": max_seq_len,
        "guardrail": {"loss_spike_factor": 3.0},
        "exit_gate": [{"metric": "short_context_quality", "max_regression": 0.01}],
        **extra,
    }


def curriculum(*lengths: int) -> list[dict]:
    return [stage(f"ctx-{n}", n) for n in lengths]


def invalid(stages, **kwargs) -> tuple[str, ...]:
    with pytest.raises(ScheduleError) as caught:
        validate_curriculum(stages, max_positions=MAX_POSITIONS, **kwargs)
    return caught.value.codes


def test_growing_curriculum_is_valid():
    validate_curriculum(curriculum(4096, 16384, 65536), max_positions=MAX_POSITIONS)


def test_repeating_a_context_length_is_allowed():
    """C1: non-decreasing, e.g. SFT then RL at the same length."""
    stages = [stage("sft", 8192), stage("rl", 8192), stage("extend", 16384)]
    validate_curriculum(stages, max_positions=MAX_POSITIONS)


def test_shrinking_context_is_rejected():
    """C1"""
    assert "context_not_monotonic" in invalid(curriculum(4096, 16384, 8192))


def test_context_beyond_model_positions_is_rejected():
    """C2"""
    with pytest.raises(ScheduleError) as caught:
        validate_curriculum(curriculum(4096, 16384), max_positions=8192)
    assert "context_exceeds_positions" in caught.value.codes


def test_declared_position_extension_allows_longer_context():
    """C2"""
    stages = [stage("ctx-4096", 4096), stage("ctx-16384", 16384, position_extension="yarn")]
    validate_curriculum(stages, max_positions=8192)


def test_growth_per_stage_is_capped():
    """C3: 4k → 64k in one jump is 16×."""
    assert "context_growth_too_large" in invalid(curriculum(4096, 65536))
    validate_curriculum(curriculum(4096, 65536), max_positions=MAX_POSITIONS, max_growth=16.0)


def test_duplicate_stage_names_are_rejected():
    """C4: promotions are recorded by stage name."""
    assert "duplicate_stage" in invalid([stage("ctx", 4096), stage("ctx", 8192)])


@pytest.mark.parametrize("field, code", [("guardrail", "missing_guardrail"), ("exit_gate", "missing_exit_gate")])
def test_every_stage_needs_a_guardrail_and_an_exit_gate(field, code):
    """C5"""
    stages = curriculum(4096, 8192)
    del stages[1][field]
    assert code in invalid(stages)


def test_all_ordering_problems_are_reported_together():
    stages = curriculum(4096, 65536, 8192)
    del stages[0]["exit_gate"]
    assert {"context_growth_too_large", "context_not_monotonic", "missing_exit_gate"} <= set(invalid(stages))


def test_stages_run_in_order():
    """C6"""
    stages = curriculum(4096, 16384, 65536)
    assert next_stage(stages, []) == "ctx-4096"
    assert next_stage(stages, ["ctx-4096"]) == "ctx-16384"
    assert next_stage(stages, ["ctx-4096", "ctx-16384"]) == "ctx-65536"
    assert next_stage(stages, ["ctx-4096", "ctx-16384", "ctx-65536"]) is None


@pytest.mark.parametrize(
    "promoted",
    [
        ["ctx-16384"],  # first stage never promoted
        ["ctx-4096", "ctx-65536"],  # middle stage skipped
        ["ctx-16384", "ctx-4096"],  # out of order
        ["ctx-4096", "ctx-unknown"],  # not in this curriculum
    ],
)
def test_skipped_or_reordered_stages_are_rejected(promoted):
    """C6: a stage starts from the promoted checkpoint of the one before it."""
    with pytest.raises(ScheduleError) as caught:
        next_stage(curriculum(4096, 16384, 65536), promoted)
    assert "stage_skipped" in caught.value.codes
