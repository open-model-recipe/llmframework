"""Deterministic data order and exact resume (SPEC §7, D1–D6)."""

import json

import pytest

from llmframework.dataloader import DeterministicLoader
from llmframework.errors import ManifestError, ResumeError
from llmframework.manifest import LicensePolicy, Manifest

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


@pytest.mark.parametrize("records", [1, 2, 3, 4, 5, 7, 16, 17, 31, 64, 97, 255, 257, 1000])
def test_every_dataset_size_is_a_true_shuffle(fake_manifest, records):
    """D3: for any size, an epoch is each record exactly once (no gaps, no repeats)."""
    manifest = fake_manifest((records,))
    loader = DeterministicLoader(manifest, seed=3, batch_size=1)
    epoch = [loader.batch(step)[0] for step in range(records)]
    assert sorted(index for _, index in epoch) == list(range(records))


def test_a_partial_last_batch_runs_on_into_the_next_epoch(fake_manifest):
    """§7: 10 records at batch size 4 drops nothing and pads nothing."""
    loader = DeterministicLoader(fake_manifest((6, 4)), seed=7, batch_size=4)
    assert loader.records == 10 and loader.steps_per_epoch == 3
    stream = [address for batch in run(loader, 0, 5) for address in batch]
    assert len(stream) == 20
    assert len(set(stream[:10])) == 10 and len(set(stream[10:])) == 10
    assert stream[:10] != stream[10:]


def test_resume_is_exact_across_a_partial_batch(fake_manifest):
    """D2 with a record count that is not a multiple of the batch."""
    manifest = fake_manifest((6, 4))
    uninterrupted = run(DeterministicLoader(manifest, seed=7, batch_size=4), 0, 9)
    state = json.loads(json.dumps(DeterministicLoader(manifest, seed=7, batch_size=4).state(3)))
    assert uninterrupted[3:] == run(DeterministicLoader.resume(state, manifest), 3, 9)


def test_order_costs_no_memory_however_large_the_dataset(fake_manifest):
    """The shuffle is computed, not stored: three billion records need no index."""
    manifest = fake_manifest((10**9, 10**9, 10**9))
    loader = DeterministicLoader(manifest, seed=7, batch_size=8)
    sizes = {shard.sha256: shard.records for shard in manifest.shards}
    addresses = [address for step in (0, 1, 10**8) for address in loader.batch(step)]
    assert len(set(addresses)) == 24
    assert all(0 <= index < sizes[sha] for sha, index in addresses)


def test_nothing_left_to_load_is_an_error(fake_manifest):
    """§7: an empty epoch would look like a finished run."""
    manifest = fake_manifest(RECORDS, quarantine=["pii", "pii", "pii"])
    with pytest.raises(ManifestError) as caught:
        DeterministicLoader(manifest, seed=7, batch_size=4)
    assert "no_data" in caught.value.codes


def test_resume_keeps_the_licence_policy_and_rejects_a_different_one(fake_manifest):
    """D4, F4: a resumed run must read the same shards as the run it continues."""
    manifest = fake_manifest(RECORDS, licenses=["Apache-2.0", "CC-BY-4.0", "CC-BY-NC-4.0"])
    open_licences = LicensePolicy(frozenset({"Apache-2.0", "CC-BY-4.0"}))
    loader = DeterministicLoader(manifest, seed=7, batch_size=4, policy=open_licences)
    state = json.loads(json.dumps(loader.state(2)))
    resumed = DeterministicLoader.resume(state, manifest)
    assert resumed.records == loader.records == 12
    assert run(resumed, 2, 6) == run(loader, 2, 6)
    with pytest.raises(ResumeError) as caught:
        DeterministicLoader.resume(state, manifest, policy=LicensePolicy(frozenset({"Apache-2.0"})))
    assert "selection_mismatch" in caught.value.codes
