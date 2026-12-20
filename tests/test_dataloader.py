"""Deterministic data order and exact resume (SPEC §7, D1–D6)."""

import json

import pytest

from llmframework.dataloader import DeterministicLoader
from llmframework.errors import ResumeError
from llmframework.manifest import Manifest

RECORDS = (5, 7, 4)  # 16 records: 4 steps per epoch at batch size 4


def run(loader, start, stop):
    return [loader.batch(step) for step in range(start, stop)]


def test_same_seed_gives_the_same_order(fake_manifest):
    """D1"""
    first = DeterministicLoader(fake_manifest(RECORDS), seed=7, batch_size=4)
    second = DeterministicLoader(fake_manifest(RECORDS), seed=7, batch_size=4)
    assert run(first, 0, 12) == run(second, 0, 12)


def test_different_seed_gives_a_different_order(fake_manifest):
    """D1"""
    manifest = fake_manifest(RECORDS)
    assert run(DeterministicLoader(manifest, seed=7, batch_size=4), 0, 4) != run(
        DeterministicLoader(manifest, seed=8, batch_size=4), 0, 4
    )


@pytest.mark.parametrize("interrupted_at", [1, 3, 4, 9])  # mid-epoch, epoch boundary, second epoch
def test_resume_matches_an_uninterrupted_run(fake_manifest, interrupted_at):
    """D2: the state must survive being written to disk as JSON."""
    manifest = fake_manifest(RECORDS)
    uninterrupted = run(DeterministicLoader(manifest, seed=7, batch_size=4), 0, 12)

    before = DeterministicLoader(manifest, seed=7, batch_size=4)
    head = run(before, 0, interrupted_at)
    state = json.loads(json.dumps(before.state(interrupted_at)))

    after = DeterministicLoader.resume(state, manifest)
    assert state["step"] == interrupted_at
    assert head + run(after, state["step"], 12) == uninterrupted


def test_each_record_is_used_exactly_once_per_epoch(fake_manifest):
    """D3"""
    manifest = fake_manifest(RECORDS)
    loader = DeterministicLoader(manifest, seed=7, batch_size=4)
    assert loader.records == 16 and loader.steps_per_epoch == 4
    everything = {(s.sha256, i) for s in manifest.shards for i in range(s.records)}
    first = [a for batch in run(loader, 0, 4) for a in batch]
    second = [a for batch in run(loader, 4, 8) for a in batch]
    assert len(first) == 16 and set(first) == everything
    assert len(second) == 16 and set(second) == everything
    assert first != second, "each epoch is reshuffled"


def test_resume_against_a_different_manifest_is_an_error(fake_manifest):
    """D4"""
    state = DeterministicLoader(fake_manifest(RECORDS), seed=7, batch_size=4).state(2)
    with pytest.raises(ResumeError) as caught:
        DeterministicLoader.resume(state, fake_manifest(RECORDS, salt="other-"))
    assert "manifest_mismatch" in caught.value.codes


def test_resume_with_a_different_batch_size_is_an_error(fake_manifest):
    """D4"""
    manifest = fake_manifest(RECORDS)
    state = DeterministicLoader(manifest, seed=7, batch_size=4).state(2)
    with pytest.raises(ResumeError) as caught:
        DeterministicLoader.resume(state, manifest, batch_size=8)
    assert "batch_size_mismatch" in caught.value.codes


def test_order_ignores_how_shards_were_listed(fake_manifest):
    """D5"""
    manifest = fake_manifest(RECORDS)
    shuffled = Manifest(shards=tuple(reversed(manifest.shards)))
    assert run(DeterministicLoader(manifest, seed=7, batch_size=4), 0, 8) == run(
        DeterministicLoader(shuffled, seed=7, batch_size=4), 0, 8
    )


def test_ranks_are_disjoint_and_together_cover_the_epoch(fake_manifest):
    """D6"""
    manifest = fake_manifest(RECORDS)
    loader = DeterministicLoader(manifest, seed=7, batch_size=2, world_size=2)
    assert loader.steps_per_epoch == 4
    epoch = []
    for step in range(4):
        rank0, rank1 = loader.batch(step, rank=0), loader.batch(step, rank=1)
        assert len(rank0) == len(rank1) == 2
        assert not set(rank0) & set(rank1)
        epoch += [*rank0, *rank1]
    assert len(set(epoch)) == 16


def test_distributed_run_sees_the_same_global_batches(fake_manifest):
    """D6: two ranks of 2 consume the same records per step as one rank of 4."""
    manifest = fake_manifest(RECORDS)
    single = DeterministicLoader(manifest, seed=7, batch_size=4)
    double = DeterministicLoader(manifest, seed=7, batch_size=2, world_size=2)
    for step in range(8):
        assert set(single.batch(step)) == set(double.batch(step, rank=0)) | set(double.batch(step, rank=1))
