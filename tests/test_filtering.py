"""Quarantine and licence filtering (SPEC §6, F1–F4)."""

import pytest

from llmframework.dataloader import DeterministicLoader
from llmframework.errors import ManifestError
from llmframework.manifest import (
    QUARANTINE_UNKNOWN_LICENSE,
    UNKNOWN_LICENSE,
    LicensePolicy,
    build_manifest,
    select_shards,
)

PERMISSIVE = LicensePolicy(allowed=frozenset({"Apache-2.0", "CC-BY-4.0"}))


def test_quarantined_shard_is_never_selected(fake_manifest):
    """F1: the licence is allowed, the quarantine still wins."""
    manifest = fake_manifest(licenses=["Apache-2.0", "Apache-2.0", "CC-BY-4.0"], quarantine=[None, "pii_found", None])
    selection = select_shards(manifest, PERMISSIVE)
    assert sorted(s.path for s in selection.included) == ["shards/0.jsonl", "shards/2.jsonl"]
    assert [(s.path, why) for s, why in selection.excluded] == [("shards/1.jsonl", "quarantined")]


def test_disallowed_license_is_excluded(fake_manifest):
    """F2"""
    manifest = fake_manifest(licenses=["Apache-2.0", "CC-BY-NC-4.0", "CC-BY-4.0"])
    selection = select_shards(manifest, PERMISSIVE)
    assert [(s.path, why) for s, why in selection.excluded] == [("shards/1.jsonl", "license_not_allowed")]


def test_every_shard_is_accounted_for(fake_manifest):
    """F3"""
    manifest = fake_manifest(
        records=(1, 2, 3, 4),
        licenses=["Apache-2.0", "GPL-3.0-only", "CC-BY-4.0", "Apache-2.0"],
        quarantine=[None, None, "needs_review", None],
    )
    selection = select_shards(manifest, PERMISSIVE)
    seen = [s.path for s in selection.included] + [s.path for s, _ in selection.excluded]
    assert sorted(seen) == sorted(s.path for s in manifest.shards)


def test_unknown_license_is_quarantined_and_cannot_be_allowed(corpus):
    """F1/I6: allow-listing UNKNOWN must not release the shard."""
    root, entries = corpus
    entries[0]["license"] = UNKNOWN_LICENSE
    manifest = build_manifest(root, entries)
    assert {s.path: s.quarantine for s in manifest.shards}["shards/a.jsonl"] == QUARANTINE_UNKNOWN_LICENSE
    reckless = LicensePolicy(allowed=frozenset({UNKNOWN_LICENSE, "CC-BY-4.0", "CC-BY-NC-4.0"}))
    assert "shards/a.jsonl" not in [s.path for s in select_shards(manifest, reckless).included]


def test_loader_never_yields_excluded_shards(fake_manifest):
    """F4"""
    manifest = fake_manifest(
        records=(4, 4, 4), licenses=["Apache-2.0", "CC-BY-NC-4.0", "Apache-2.0"], quarantine=[None, None, "pii_found"]
    )
    allowed_sha = manifest.shards[0].sha256
    loader = DeterministicLoader(manifest, seed=0, batch_size=2, policy=PERMISSIVE)
    assert loader.records == 4
    seen = {address for step in range(3 * loader.steps_per_epoch) for address in loader.batch(step)}
    assert {shard for shard, _ in seen} == {allowed_sha}


def test_loader_refuses_to_start_with_no_usable_data(fake_manifest):
    """F4: an empty selection is an error, not an empty epoch."""
    manifest = fake_manifest(licenses=["CC-BY-NC-4.0"] * 3)
    with pytest.raises(ManifestError) as caught:
        DeterministicLoader(manifest, seed=0, batch_size=2, policy=PERMISSIVE)
    assert "no_data" in caught.value.codes
