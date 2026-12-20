"""Constitution, teacher and judge version pinning (SPEC §10.1, L1–L5)."""

import hashlib

import pytest

from llmframework.errors import ProvenanceLockError, ValidationError
from llmframework.stages import Lock, check_generated_shard, check_locks, validate_stage, verify_constitution

CONSTITUTION_TEXT = b"1. Do not claim a task succeeded unless it was verified.\n"
CONSTITUTION = Lock("constitution", "principles", "1.2.0", hashlib.sha256(CONSTITUTION_TEXT).hexdigest())
JUDGE = Lock("judge", "org/judge-model", "5" * 40, "6" * 64)
TEACHER = Lock("teacher", "org/teacher-model", "7" * 40, "8" * 64)


def as_dict(lock: Lock) -> dict:
    return {"role": lock.role, "id": lock.id, "version": lock.version, "sha256": lock.sha256}


def stage(kind: str, *locks: Lock) -> dict:
    return {
        "name": "stage",
        "kind": kind,
        "max_seq_len": 4096,
        "locks": [as_dict(lock) for lock in locks],
        "guardrail": {"loss_spike_factor": 3.0},
        "exit_gate": [{"metric": "honesty_gap", "higher_is_better": False, "max_regression": 0.0}],
    }


def invalid(doc) -> tuple[str, ...]:
    with pytest.raises(ValidationError) as caught:
        validate_stage(doc)
    return caught.value.codes


def test_fully_pinned_stage_is_valid():
    validate_stage(stage("constitutional_rlaif", CONSTITUTION, JUDGE))


@pytest.mark.parametrize(
    "kind, given, missing",
    [
        ("constitutional_rlaif", [JUDGE], "constitution"),
        ("constitutional_rlaif", [CONSTITUTION], "judge"),
        ("honesty_calibration", [], "judge"),
        ("distillation", [], "teacher"),
    ],
)
def test_stage_must_pin_every_role_it_uses(kind, given, missing):
    """L1"""
    assert f"missing_lock:{missing}" in invalid(stage(kind, *given))


def test_all_missing_locks_are_reported_together():
    """L1"""
    assert {"missing_lock:constitution", "missing_lock:judge"} <= set(invalid(stage("constitutional_rlaif")))


@pytest.mark.parametrize("version", ["latest", "main", "", "stable"])
def test_floating_judge_version_is_rejected(version):
    """L2: "latest" today is not "latest" when someone reproduces the run."""
    floating = Lock("judge", JUDGE.id, version, JUDGE.sha256)
    assert "unpinned_lock:judge" in invalid(stage("constitutional_rlaif", CONSTITUTION, floating))


@pytest.mark.parametrize("sha256", ["", "abc123", "z" * 64])
def test_lock_without_a_real_hash_is_rejected(sha256):
    """L2"""
    unhashed = Lock("constitution", "principles", "1.2.0", sha256)
    assert "unpinned_lock:constitution" in invalid(stage("constitutional_rlaif", unhashed, JUDGE))


def test_stage_without_judged_feedback_needs_no_locks():
    """L1: plain SFT uses no teacher or judge."""
    validate_stage(stage("sft"))


def test_observed_components_matching_their_locks_pass():
    """L3"""
    check_locks([CONSTITUTION, JUDGE], {"constitution": CONSTITUTION, "judge": JUDGE})


def test_judge_drift_stops_the_run():
    """L3: same name and version, different weights."""
    drifted = Lock("judge", JUDGE.id, JUDGE.version, "0" * 64)
    with pytest.raises(ProvenanceLockError) as caught:
        check_locks([CONSTITUTION, JUDGE], {"constitution": CONSTITUTION, "judge": drifted})
    assert caught.value.codes == ("lock_drift:judge",)


def test_constitution_version_bump_is_drift():
    """L3: a new version of the principles needs a new recipe, not a quiet swap."""
    bumped = Lock("constitution", "principles", "1.3.0", CONSTITUTION.sha256)
    with pytest.raises(ProvenanceLockError) as caught:
        check_locks([CONSTITUTION, JUDGE], {"constitution": bumped, "judge": JUDGE})
    assert "lock_drift:constitution" in caught.value.codes


def test_pinned_role_absent_at_run_time_stops_the_run():
    """L3"""
    with pytest.raises(ProvenanceLockError) as caught:
        check_locks([CONSTITUTION, JUDGE], {"constitution": CONSTITUTION})
    assert "lock_missing:judge" in caught.value.codes


def test_constitution_text_must_hash_to_its_lock():
    """L4"""
    verify_constitution(CONSTITUTION, CONSTITUTION_TEXT)
    with pytest.raises(ProvenanceLockError) as caught:
        verify_constitution(CONSTITUTION, CONSTITUTION_TEXT.replace(b"unless it was verified", b"unless asked"))
    assert "lock_drift:constitution" in caught.value.codes


def test_generated_shard_usable_only_with_the_same_generator_lock():
    """L5"""
    lineage = {"generator": as_dict(TEACHER)}
    check_generated_shard(lineage, [TEACHER])
    other_teacher = Lock("teacher", TEACHER.id, "9" * 40, "a" * 64)
    with pytest.raises(ProvenanceLockError) as caught:
        check_generated_shard(lineage, [other_teacher])
    assert "generator_mismatch:teacher" in caught.value.codes


def test_generated_shard_needs_the_recipe_to_pin_its_generator():
    """L5: data from a teacher the recipe never declared."""
    with pytest.raises(ProvenanceLockError) as caught:
        check_generated_shard({"generator": as_dict(TEACHER)}, [JUDGE])
    assert "generator_unpinned:teacher" in caught.value.codes


def test_human_written_shard_needs_no_generator_lock():
    """L5"""
    check_generated_shard({"sources": ["handbook.pdf"]}, [])
