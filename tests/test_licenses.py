"""Licence identifiers are SPDX ids, LicenseRef-*, or UNKNOWN (SPEC §6, M7)."""

import pytest

from llmframework.errors import ManifestError
from llmframework.ingest import Source, convert
from llmframework.licenses import SPDX_IDS, canonical_license
from llmframework.manifest import LicensePolicy, build_manifest, select_shards


@pytest.mark.parametrize(
    "given, canonical",
    [
        ("Apache-2.0", "Apache-2.0"),
        ("apache-2.0", "Apache-2.0"),  # how model hubs usually write it
        ("  cc-by-4.0 ", "CC-BY-4.0"),
        ("MIT", "MIT"),
        ("LicenseRef-research-only", "LicenseRef-research-only"),
    ],
)
def test_known_identifiers_are_stored_in_one_spelling(given, canonical):
    """M7: an allow-list matches exactly, so there must be exactly one spelling."""
    assert canonical_license(given) == canonical


@pytest.mark.parametrize(
    "given", ["apache", "Apache 2.0", "Apache-2", "CC-BY", "MIT OR Apache-2.0", "proprietary", "", None, 42, "UNKNOWN"]
)
def test_anything_else_is_not_a_licence(given):
    """M7: free text, version-less names and SPDX expressions are all rejected."""
    with pytest.raises(ManifestError) as caught:
        canonical_license(given)
    assert caught.value.codes == ("invalid_license",)


def test_unknown_is_only_accepted_where_it_means_quarantine():
    assert canonical_license("UNKNOWN", allow_unknown=True) == "UNKNOWN"


def test_the_bundled_list_is_the_spdx_list():
    assert len(SPDX_IDS) > 600
    assert {"Apache-2.0", "MIT", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0", "AGPL-3.0-only"} <= SPDX_IDS


def test_a_manifest_refuses_a_misspelt_licence(corpus):
    """M7"""
    root, entries = corpus
    entries[0]["license"] = "apache"
    with pytest.raises(ManifestError) as caught:
        build_manifest(root, entries)
    assert "invalid_license" in caught.value.codes and "shards/a.jsonl" in str(caught.value)


def test_a_manifest_stores_the_canonical_spelling(corpus):
    """M7: data labelled apache-2.0 is selected by a policy that allows Apache-2.0."""
    root, entries = corpus
    entries[0]["license"] = "apache-2.0"
    manifest = build_manifest(root, entries)
    selection = select_shards(manifest, LicensePolicy(frozenset({"APACHE-2.0"})))
    assert [shard.path for shard in selection.included] == ["shards/a.jsonl"]
    assert selection.included[0].license == "Apache-2.0"


def test_a_policy_with_a_misspelt_entry_is_an_error_not_an_empty_allow_list():
    """M7"""
    with pytest.raises(ManifestError) as caught:
        LicensePolicy(frozenset({"Apache-2.0", "CC-BY"}))
    assert "invalid_license" in caught.value.codes


def test_ingestion_refuses_a_misspelt_licence_before_writing_anything(tmp_path):
    """M7: a wrong licence is a mistake to fix; only a missing one is quarantined (I6)."""
    (tmp_path / "notes.txt").write_text("some text", encoding="utf-8")
    with pytest.raises(ManifestError) as caught:
        convert([Source(tmp_path / "notes.txt", license="creative commons")], tmp_path / "out")
    assert "invalid_license" in caught.value.codes
    assert not (tmp_path / "out").exists()
