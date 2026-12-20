"""Stability guardrails: loss spikes, non-finite losses, router collapse (SPEC §9, S1–S4)."""

import math

import pytest

from llmframework.guardrails import Action, StabilityMonitor, StabilityPolicy

POLICY = StabilityPolicy(loss_spike_factor=3.0, window=10, max_rollbacks=2, min_router_entropy=0.5)
BALANCED = [0.25, 0.25, 0.25, 0.25]
COLLAPSED = [0.97, 0.01, 0.01, 0.01]


def warmed_up(policy: StabilityPolicy = POLICY) -> tuple[StabilityMonitor, int]:
    """A monitor that has seen a steady, slowly falling loss."""
    monitor = StabilityMonitor(policy)
    for step in range(30):
        assert monitor.observe(step, 2.0 - 0.01 * step, expert_load=BALANCED) is Action.CONTINUE
    return monitor, 30


def test_stable_training_continues():
    """S1"""
    monitor, _ = warmed_up()
    assert monitor.rollbacks == 0


def test_ordinary_noise_is_not_a_spike():
    """S1: +50% is noise against a 3× threshold."""
    monitor, step = warmed_up()
    assert monitor.observe(step, 2.6, expert_load=BALANCED) is Action.CONTINUE


def test_loss_spike_triggers_rollback():
    """S2"""
    monitor, step = warmed_up()
    assert monitor.observe(step, 9.0, expert_load=BALANCED) is Action.ROLLBACK
    assert monitor.rollbacks == 1


@pytest.mark.parametrize("loss", [math.nan, math.inf])
def test_non_finite_loss_triggers_rollback(loss):
    """S2"""
    monitor, step = warmed_up()
    assert monitor.observe(step, loss, expert_load=BALANCED) is Action.ROLLBACK


def test_a_spike_does_not_poison_the_baseline():
    """S2: after a rollback, the same spike must be caught again."""
    monitor, step = warmed_up()
    assert monitor.observe(step, 9.0) is Action.ROLLBACK
    assert monitor.observe(step, 1.7) is Action.CONTINUE
    assert monitor.observe(step + 1, 9.0) is Action.ROLLBACK


def test_run_aborts_after_too_many_rollbacks():
    """S3: no infinite rollback loop."""
    monitor, step = warmed_up()
    assert monitor.observe(step, 9.0) is Action.ROLLBACK
    assert monitor.observe(step, 9.0) is Action.ROLLBACK
    assert monitor.observe(step, 9.0) is Action.ABORT


def test_router_collapse_triggers_rollback():
    """S4: the loss still looks healthy while one expert takes all the traffic."""
    monitor, step = warmed_up()
    assert monitor.observe(step, 1.7, expert_load=COLLAPSED) is Action.ROLLBACK


def test_dense_models_have_no_router_to_check():
    """S4: no expert load, no router check."""
    monitor = StabilityMonitor(StabilityPolicy(loss_spike_factor=3.0, window=10))
    for step in range(30):
        assert monitor.observe(step, 2.0) is Action.CONTINUE


def test_a_run_stops_when_its_budget_is_spent():
    """S5: the estimate is a forecast; the budget is the limit."""
    from llmframework.guardrails import Budget

    budget = Budget(max_gpu_hours=10.0)
    assert budget.check(gpu_hours=10.0, train_tokens=1.0e12) is Action.CONTINUE, "no token limit was set"
    assert budget.check(gpu_hours=10.01, train_tokens=0.0) is Action.ABORT
    assert Budget(max_train_tokens=100.0).check(gpu_hours=999.0, train_tokens=101.0) is Action.ABORT


@pytest.mark.parametrize("spent", [math.nan, math.inf])
def test_a_spend_that_cannot_be_measured_stops_the_run(spent):
    """S5: fail closed."""
    from llmframework.guardrails import Budget

    assert Budget(max_gpu_hours=10.0).check(gpu_hours=spent, train_tokens=0.0) is Action.ABORT
