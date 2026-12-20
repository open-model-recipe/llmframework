"""Checkpoint promotion gates block on regression (SPEC §11, G1–G6)."""

import math

import pytest

from llmframework.gates import EvalReport, Gate, evaluate_promotion

GATES = [
    Gate("tool_accuracy", max_regression=0.01),
    Gate("schema_validity", floor=0.99),
    Gate("grounding", max_regression=0.02),
    Gate("latency_p95_ms", higher_is_better=False, max_regression=0.10),
]

BASELINE = EvalReport({"tool_accuracy": 0.900, "schema_validity": 0.995, "grounding": 0.800, "latency_p95_ms": 400.0})


def candidate(**changes) -> EvalReport:
    return EvalReport({**BASELINE.metrics, **changes})


def reasons(decision) -> dict[str, str]:
    return {failure.metric: failure.reason for failure in decision.failures}


def test_equal_or_better_candidate_is_promoted():
    """G1"""
    decision = evaluate_promotion(candidate(tool_accuracy=0.93, latency_p95_ms=380.0), BASELINE, GATES)
    assert decision.promoted and decision.failures == ()


def test_regression_beyond_tolerance_blocks():
    """G1: 0.900 → 0.880 is a 2.2% drop against a 1% tolerance."""
    decision = evaluate_promotion(candidate(tool_accuracy=0.880), BASELINE, GATES)
    assert not decision.promoted
    assert reasons(decision) == {"tool_accuracy": "regression"}


def test_regression_within_tolerance_passes():
    """G1: 0.900 → 0.895 is a 0.6% drop."""
    assert evaluate_promotion(candidate(tool_accuracy=0.895), BASELINE, GATES).promoted


def test_a_gain_elsewhere_does_not_offset_a_regression():
    """G2"""
    decision = evaluate_promotion(candidate(tool_accuracy=0.99, grounding=0.70), BASELINE, GATES)
    assert not decision.promoted
    assert reasons(decision) == {"grounding": "regression"}


def test_every_failing_gate_is_reported():
    """G2"""
    decision = evaluate_promotion(candidate(tool_accuracy=0.5, grounding=0.5, schema_validity=0.5), BASELINE, GATES)
    assert reasons(decision) == {
        "tool_accuracy": "regression",
        "grounding": "regression",
        "schema_validity": "below_floor",
    }


def test_missing_metric_blocks():
    """G3: fail closed."""
    metrics = {k: v for k, v in BASELINE.metrics.items() if k != "grounding"}
    decision = evaluate_promotion(EvalReport(metrics), BASELINE, GATES)
    assert not decision.promoted
    assert reasons(decision) == {"grounding": "missing"}


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_metric_blocks(value):
    """G3: NaN compares false with everything, so it must be checked explicitly."""
    decision = evaluate_promotion(candidate(tool_accuracy=value), BASELINE, GATES)
    assert not decision.promoted
    assert reasons(decision) == {"tool_accuracy": "not_finite"}


def test_latency_regression_blocks():
    """G4: for latency, higher is worse. 400 → 460 ms is +15% against a 10% tolerance."""
    decision = evaluate_promotion(candidate(latency_p95_ms=460.0), BASELINE, GATES)
    assert reasons(decision) == {"latency_p95_ms": "regression"}


def test_lower_latency_is_not_a_regression():
    """G4"""
    assert evaluate_promotion(candidate(latency_p95_ms=200.0), BASELINE, GATES).promoted


def test_floor_blocks_even_when_the_baseline_was_also_below_it():
    """G5: a floor is absolute, not relative to a bad baseline."""
    weak_baseline = EvalReport({**BASELINE.metrics, "schema_validity": 0.90})
    decision = evaluate_promotion(candidate(schema_validity=0.95), weak_baseline, GATES)
    assert reasons(decision) == {"schema_validity": "below_floor"}


def test_floor_for_a_lower_is_better_metric_is_a_ceiling():
    """G4, G5"""
    gates = [Gate("latency_p95_ms", higher_is_better=False, floor=500.0)]
    assert evaluate_promotion(candidate(latency_p95_ms=450.0), BASELINE, gates).promoted
    assert reasons(evaluate_promotion(candidate(latency_p95_ms=650.0), BASELINE, gates)) == {
        "latency_p95_ms": "below_floor"
    }


def test_no_baseline_blocks_unless_bootstrap_is_declared():
    """G6"""
    blocked = evaluate_promotion(candidate(), None, GATES)
    assert not blocked.promoted
    assert set(reasons(blocked).values()) == {"no_baseline"}
    assert evaluate_promotion(candidate(), None, GATES, bootstrap=True).promoted


def test_bootstrap_still_enforces_floors():
    """G5, G6"""
    decision = evaluate_promotion(candidate(schema_validity=0.5), None, GATES, bootstrap=True)
    assert reasons(decision) == {"schema_validity": "below_floor"}
