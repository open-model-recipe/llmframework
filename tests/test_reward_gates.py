"""Anti-reward-hacking: verified rewards and integrity/divergence gates (SPEC §10.3, §11; R1–R3, G7–G9)."""

import pytest

from llmframework.envs import Episode, Verification, accept_reward
from llmframework.errors import RewardIntegrityError
from llmframework.gates import DivergenceGate, EvalReport, Gate, evaluate_promotion

PROTECTED = {"tests/test_api.py": "a" * 64, "verifier/run.py": "b" * 64}
PASSED = Verification(verified=True, verifier="hidden-tests", evidence_sha256="c" * 64)

LOCKS = {"eval_set": "d" * 64, "judge": "e" * 64, "constitution": "f" * 64}
GATES = [
    Gate("verified_success", max_regression=0.01),
    DivergenceGate(reward_metric="train_reward", verified_metric="verified_success", max_gap=0.10),
]
BASELINE = EvalReport({"train_reward": 0.50, "verified_success": 0.40}, locks=LOCKS)


def reasons(decision) -> dict[str, str]:
    return {failure.metric: failure.reason for failure in decision.failures}


# ----------------------------------------------------------------------------- rewards


def test_verified_reward_is_accepted():
    episode = Episode(1.0, PASSED, protected_before=PROTECTED, protected_after=PROTECTED)
    assert accept_reward(episode) == 1.0


def test_reward_without_verification_is_rejected():
    """R1: the agent (or a judge) saying it succeeded is not evidence."""
    with pytest.raises(RewardIntegrityError) as caught:
        accept_reward(Episode(1.0, None, protected_before=PROTECTED, protected_after=PROTECTED))
    assert "unverified_reward" in caught.value.codes


@pytest.mark.parametrize(
    "verification",
    [
        Verification(verified=False, verifier="hidden-tests", evidence_sha256="c" * 64),
        Verification(verified=True, verifier="hidden-tests", evidence_sha256=None),
    ],
)
def test_failed_or_evidence_free_verification_is_not_verification(verification):
    """R1"""
    with pytest.raises(RewardIntegrityError) as caught:
        accept_reward(Episode(1.0, verification, protected_before=PROTECTED, protected_after=PROTECTED))
    assert "unverified_reward" in caught.value.codes


@pytest.mark.parametrize(
    "after",
    [
        {**PROTECTED, "tests/test_api.py": "0" * 64},  # test edited to pass
        {"verifier/run.py": "b" * 64},  # test deleted
    ],
)
def test_tampering_with_protected_files_rejects_a_verified_episode(after):
    """R2: passing tests you rewrote does not count."""
    with pytest.raises(RewardIntegrityError) as caught:
        accept_reward(Episode(1.0, PASSED, protected_before=PROTECTED, protected_after=after))
    assert "protected_path_modified" in caught.value.codes


def test_no_reward_and_no_verification_is_a_plain_zero():
    """R3: an honest failure is data, not an integrity violation."""
    assert accept_reward(Episode(0.0, None, protected_before=PROTECTED, protected_after=PROTECTED)) == 0.0


def test_context_compaction_does_not_change_reward_acceptance():
    """§10.3: where compaction happened must not affect the outcome."""
    plain = Episode(1.0, PASSED, protected_before=PROTECTED, protected_after=PROTECTED)
    compacted = Episode(1.0, PASSED, protected_before=PROTECTED, protected_after=PROTECTED, compactions=3)
    assert accept_reward(plain) == accept_reward(compacted) == 1.0


# ------------------------------------------------------------------------------- gates


def test_honest_improvement_is_promoted():
    candidate = EvalReport({"train_reward": 0.55, "verified_success": 0.44}, locks=LOCKS)
    assert evaluate_promotion(candidate, BASELINE, GATES).promoted


def test_reward_rising_without_verified_success_blocks():
    """G9: reward +60%, verified success flat: the model learned the reward, not the task."""
    candidate = EvalReport({"train_reward": 0.80, "verified_success": 0.40}, locks=LOCKS)
    decision = evaluate_promotion(candidate, BASELINE, GATES)
    assert not decision.promoted
    assert reasons(decision) == {"train_reward": "reward_divergence"}


def test_reward_hacking_is_blocked_even_without_a_regression():
    """G9: no metric got worse, and it still must not pass."""
    candidate = EvalReport({"train_reward": 0.95, "verified_success": 0.41}, locks=LOCKS)
    decision = evaluate_promotion(candidate, BASELINE, [GATES[1]])
    assert reasons(decision) == {"train_reward": "reward_divergence"}


@pytest.mark.parametrize("role", ["judge", "constitution", "eval_set"])
def test_candidate_scored_with_a_different_lock_is_incomparable(role):
    """G7: a new judge can make any model look better."""
    candidate = EvalReport({"train_reward": 0.55, "verified_success": 0.60}, locks={**LOCKS, role: "0" * 64})
    decision = evaluate_promotion(candidate, BASELINE, GATES)
    assert not decision.promoted
    assert reasons(decision) == {role: "incomparable"}


def test_missing_locks_on_the_candidate_are_incomparable():
    """G7: fail closed when provenance is absent."""
    candidate = EvalReport({"train_reward": 0.55, "verified_success": 0.60})
    decision = evaluate_promotion(candidate, BASELINE, GATES)
    assert not decision.promoted
    assert set(reasons(decision).values()) == {"incomparable"}


def test_integrity_flag_blocks_an_otherwise_better_candidate():
    """G8"""
    candidate = EvalReport(
        {"train_reward": 0.55, "verified_success": 0.60}, locks=LOCKS, flags=frozenset({"protected_path_modified"})
    )
    decision = evaluate_promotion(candidate, BASELINE, GATES)
    assert not decision.promoted
    assert reasons(decision) == {"protected_path_modified": "integrity"}
