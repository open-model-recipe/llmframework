"""Immutable manifest: hash verification and tamper rejection (SPEC §6, M1–M6)."""

import re

import pytest

from llmframework.errors import ManifestError, TamperError
from llmframework.manifest import build_manifest, load_manifest, quarantine_shard, save_manifest, verify_manifest


def test_id_is_a_sha256_independent_of_listing_order(corpus):
    """M1"""
    root, entries = corpus
    forward = build_manifest(root, entries)
    backward = build_manifest(root, list(reversed(entries)))
    assert re.fullmatch(r"[0-9a-f]{64}", forward.id)
    assert forward.id == backward.id


def test_metadata_is_part_of_the_identity(corpus):
    """M1: relabelling a licence is a different manifest, not a silent edit."""
    root, entries = corpus
    relabelled = [dict(e, license="Apache-2.0") for e in entries]
    assert build_manifest(root, entries).id != build_manifest(root, relabelled).id


def test_untouched_data_verifies(corpus):
    """M2"""
    root, entries = corpus
    manifest = build_manifest(root, entries)
    assert [s.records for s in sorted(manifest.shards, key=lambda s: s.path)] == [3, 2, 4]
    verify_manifest(manifest, root)


def test_modified_shard_is_rejected(corpus):
    """M2: a same-length edit, which a size check alone would miss."""
    root, entries = corpus
    manifest = build_manifest(root, entries)
    target = root / "shards/b.jsonl"
    target.write_bytes(target.read_bytes().replace(b"beta one", b"beta 0ne"))
    with pytest.raises(TamperError) as caught:
        verify_manifest(manifest, root)
    assert "shard_modified" in caught.value.codes
    assert "shards/b.jsonl" in str(caught.value)


def test_appended_record_is_rejected(corpus):
    """M2: poisoning by appending."""
    root, entries = corpus
    manifest = build_manifest(root, entries)
    with open(root / "shards/a.jsonl", "ab") as fh:
        fh.write(b'{"id": "x", "text": "injected"}\n')
    with pytest.raises(TamperError) as caught:
        verify_manifest(manifest, root)
    assert "shard_modified" in caught.value.codes


def test_missing_shard_is_rejected(corpus):
    """M3"""
    root, entries = corpus
    manifest = build_manifest(root, entries)
    (root / "shards/c.jsonl").unlink()
    with pytest.raises(TamperError) as caught:
        verify_manifest(manifest, root)
    assert "shard_missing" in caught.value.codes
    assert "shards/c.jsonl" in str(caught.value)


def test_saved_manifest_round_trips(corpus, tmp_path):
    """M4 (positive case)"""
    root, entries = corpus
    manifest = build_manifest(root, entries)
    save_manifest(manifest, tmp_path / "manifest.json")
    loaded = load_manifest(tmp_path / "manifest.json")
    assert loaded.id == manifest.id
    assert set(loaded.shards) == set(manifest.shards)


def test_edited_manifest_file_is_rejected(corpus, tmp_path):
    """M4: laundering a licence by editing the manifest file."""
    root, entries = corpus
    path = tmp_path / "manifest.json"
    save_manifest(build_manifest(root, entries), path)
    text = path.read_text(encoding="utf-8")
    assert "CC-BY-NC-4.0" in text
    path.write_text(text.replace("CC-BY-NC-4.0", "Apache-2.0"), encoding="utf-8")
    with pytest.raises(TamperError) as caught:
        load_manifest(path)
    assert "manifest_modified" in caught.value.codes


def test_a_change_is_a_new_manifest_with_a_parent(corpus):
    """M5"""
    root, entries = corpus
    original = build_manifest(root, entries)
    original_id = original.id
    amended = quarantine_shard(original, "shards/b.jsonl", "pii_found")
    assert amended.id != original_id
    assert amended.parent == original_id
    assert original.id == original_id
    assert all(s.quarantine is None for s in original.shards)
    assert {s.path: s.quarantine for s in amended.shards}["shards/b.jsonl"] == "pii_found"


def test_a_shard_without_a_license_cannot_be_listed(corpus):
    """M6"""
    root, entries = corpus
    del entries[1]["license"]
    with pytest.raises(ManifestError) as caught:
        build_manifest(root, entries)
    assert "missing_license" in caught.value.codes
