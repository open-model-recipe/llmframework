"""Token census: training tokens per manifest and tokenizer (SPEC §4.1, T1–T4)."""

import json

import pytest
from conftest import TOKENIZER

from llmframework.census import census_path, count_tokens, load_census, save_census
from llmframework.errors import ManifestError, TamperError
from llmframework.manifest import LicensePolicy, build_manifest, quarantine_shard


def words(text: str) -> int:
    """A stand-in tokenizer: one token per word."""
    return len(text.split())


@pytest.fixture
def manifest(corpus):
    root, entries = corpus
    return build_manifest(root, entries), root


def test_tokens_are_counted_with_the_tokenizer_given(manifest):
    """T1: the fixture holds nine two- or three-word records: 3×"alpha …", 2×"beta …", 4×"gamma …"."""
    built, root = manifest
    census = count_tokens(built, root, words, TOKENIZER)
    assert census.exact and census.tokenizer_sha256 == TOKENIZER
    assert census.total(built) == 2 + 2 + 2 + 2 + 2 + 2 + 2 + 2 + 2
    assert "counted with tokenizer" in census.assumption


def test_without_a_tokenizer_the_count_is_approximate_and_says_so(manifest):
    """T1, T4: bytes of text ÷ 4, never presented as a measurement."""
    built, root = manifest
    census = count_tokens(built, root)
    texts = ["alpha one", "alpha two", "alpha three", "beta one", "beta two",
             "gamma one", "gamma two", "gamma three", "gamma four"]  # fmt: skip
    assert not census.exact
    assert census.total(built) == sum(-(-len(text.encode()) // 4) for text in texts)
    assert "approximate" in census.assumption


def test_the_total_follows_the_licence_policy(manifest):
    """T2: tokens a recipe may not train on do not count toward its cost."""
    built, root = manifest
    census = count_tokens(built, root, words, TOKENIZER)
    assert census.total(built, LicensePolicy(frozenset({"Apache-2.0"}))) == 6
    assert census.total(built, LicensePolicy(frozenset({"Apache-2.0", "CC-BY-4.0"}))) == 10


def test_quarantined_shards_are_neither_read_nor_counted(manifest):
    """T2, F1"""
    built, root = manifest
    quarantined = quarantine_shard(built, "shards/c.jsonl", "pii")
    (root / "shards/c.jsonl").unlink()  # proves the shard is never opened
    census = count_tokens(quarantined, root, words, TOKENIZER)
    assert census.total(quarantined) == 10


def test_a_census_belongs_to_one_manifest(manifest):
    """T3: quarantining a shard makes a new manifest, and the old count no longer applies."""
    built, root = manifest
    census = count_tokens(built, root, words, TOKENIZER)
    with pytest.raises(ManifestError) as caught:
        census.total(quarantine_shard(built, "shards/c.jsonl", "pii"))
    assert "census_mismatch" in caught.value.codes


def test_counting_tokens_does_not_change_the_manifest(manifest):
    """T3: the census is kept beside the manifest, one file per tokenizer."""
    built, root = manifest
    before = built.id
    exact, rough = count_tokens(built, root, words, TOKENIZER), count_tokens(built, root)
    assert built.id == before
    assert census_path(root, exact).name == f"census-{TOKENIZER[:16]}.json"
    assert census_path(root, rough).name == "census-approximate.json"


def test_a_census_round_trips_and_an_edited_one_is_rejected(manifest, tmp_path):
    built, root = manifest
    census = count_tokens(built, root, words, TOKENIZER)
    path = tmp_path / "census.json"
    save_census(census, path)
    assert load_census(path) == census

    document = json.loads(path.read_text(encoding="utf-8"))
    document["tokens"] = {shard: 1 for shard in document["tokens"]}  # a cheaper run, on paper
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(TamperError) as caught:
        load_census(path)
    assert "census_modified" in caught.value.codes


def test_a_tokenizer_function_needs_its_hash(manifest):
    built, root = manifest
    with pytest.raises(ValueError):
        count_tokens(built, root, words)
