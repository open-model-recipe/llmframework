"""`base` vs `scratch`: validation and tokenizer/blueprint mismatch rejection (SPEC §3, P1–P16)."""

import pytest
from conftest import ARCHITECTURE, OTHER_TOKENIZER, REVISION, TOKENIZER

from llmframework.errors import PreflightError, ValidationError
from llmframework.recipe import CheckpointInfo, TokenizerInfo, parse_recipe, preflight

UPCYCLE = {"kind": "moe_upcycle", "experts": 8, "top_k": 2, "acknowledge": "architecture-change"}


def checkpoint(**changes) -> CheckpointInfo:
    fields = dict(
        id="allenai/Olmo-3-1025-7B",
        revision=REVISION,
        tokenizer_sha256=TOKENIZER,
        vocab_size=100278,
        family="dense",
        architecture_sha256=ARCHITECTURE,
        license="Apache-2.0",
        max_positions=65536,
    )
    return CheckpointInfo(**(fields | changes))


def invalid(doc) -> tuple[str, ...]:
    with pytest.raises(ValidationError) as caught:
        parse_recipe(doc)
    return caught.value.codes


def blocked(doc, *, tokenizer, ckpt=None) -> tuple[str, ...]:
    with pytest.raises(PreflightError) as caught:
        preflight(parse_recipe(doc), tokenizer=tokenizer, checkpoint=ckpt)
    return caught.value.codes


# ------------------------------------------------------------------ static validation


def test_valid_documents_parse(base_doc, scratch_doc):
    """P1"""
    assert parse_recipe(base_doc).mode == "base"
    assert parse_recipe(scratch_doc).mode == "scratch"


def test_recipe_hash_ignores_key_order(base_doc):
    reordered = dict(reversed(list(base_doc.items())))
    assert parse_recipe(base_doc).hash == parse_recipe(reordered).hash


@pytest.mark.parametrize("mode", [None, "finetune", "BASE", ""])
def test_unknown_or_missing_mode_is_rejected(base_doc, mode):
    """P1"""
    base_doc["init"]["mode"] = mode
    assert "unknown_mode" in invalid(base_doc)


@pytest.mark.parametrize("revision", ["main", "v1.0", "a81bae4", None])
def test_base_requires_an_immutable_revision(base_doc, revision):
    """P2: branches, tags and short hashes can move or collide."""
    base_doc["init"]["revision"] = revision
    assert "unpinned_revision" in invalid(base_doc)


def test_base_requires_a_checkpoint_and_a_tokenizer(base_doc):
    """P2, P3"""
    del base_doc["init"]["checkpoint"], base_doc["init"]["tokenizer_sha256"]
    codes = invalid(base_doc)
    assert "missing_checkpoint" in codes and "missing_tokenizer" in codes


def test_base_must_not_carry_a_blueprint(base_doc, scratch_doc):
    """P4"""
    base_doc["init"]["blueprint"] = scratch_doc["init"]["blueprint"]
    assert "ambiguous_init" in invalid(base_doc)


def test_scratch_must_not_name_a_checkpoint(scratch_doc):
    """P10"""
    scratch_doc["init"] |= {"checkpoint": "allenai/Olmo-3-1025-7B", "revision": REVISION}
    assert "ambiguous_init" in invalid(scratch_doc)


@pytest.mark.parametrize(
    "field, code",
    [
        ("blueprint", "missing_blueprint"),
        ("tokenizer_sha256", "missing_tokenizer"),
        ("seed", "missing_seed"),
        ("schedule", "missing_schedule"),
    ],
)
def test_scratch_requires_blueprint_tokenizer_seed_and_schedule(scratch_doc, field, code):
    """P10"""
    del scratch_doc["init"][field]
    assert code in invalid(scratch_doc)


def test_all_problems_are_reported_together(scratch_doc):
    """§3.3: one round trip, not one failure per attempt."""
    del scratch_doc["init"]["seed"], scratch_doc["init"]["schedule"], scratch_doc["budget"]
    assert {"missing_seed", "missing_schedule", "missing_budget"} <= set(invalid(scratch_doc))


def test_moe_blueprint_requires_moe_configuration(scratch_doc):
    """P12"""
    scratch_doc["init"]["blueprint"]["family"] = "moe"
    assert "missing_moe_config" in invalid(scratch_doc)
    scratch_doc["init"]["blueprint"]["moe"] = {"experts": 8, "top_k": 2}
    assert parse_recipe(scratch_doc).mode == "scratch"


def test_blueprint_must_cover_the_longest_stage_context(scratch_doc):
    """P13"""
    scratch_doc["stages"].append({"name": "long", "kind": "sft", "method": "full", "max_seq_len": 16384})
    assert "context_exceeds_blueprint" in invalid(scratch_doc)


def test_transform_must_be_acknowledged(base_doc):
    """P8: the gate on MoE upcycling."""
    base_doc["init"]["transforms"] = [{k: v for k, v in UPCYCLE.items() if k != "acknowledge"}]
    assert "transform_not_acknowledged" in invalid(base_doc)
    base_doc["init"]["transforms"] = [UPCYCLE]
    assert parse_recipe(base_doc).mode == "base"


def test_transforms_are_base_only(scratch_doc):
    """§3.1: a scratch model is shaped by its blueprint, not by transforms."""
    scratch_doc["init"]["transforms"] = [UPCYCLE]
    assert "ambiguous_init" in invalid(scratch_doc)


@pytest.mark.parametrize(
    "section, code",
    [("budget", "missing_budget"), ("abort", "missing_abort_policy")],
)
def test_budget_and_abort_policy_are_required_in_both_modes(base_doc, scratch_doc, section, code):
    """P14, P15"""
    for doc in (base_doc, scratch_doc):
        del doc[section]
        assert code in invalid(doc)


@pytest.mark.parametrize("manifest", [None, "latest", "data/manifest.json"])
def test_manifest_must_be_pinned_by_id(base_doc, manifest):
    """P16"""
    base_doc["data"]["manifest"] = manifest
    assert "unpinned_manifest" in invalid(base_doc)


# --------------------------------------------------------------------------- preflight


def test_matching_base_passes_preflight(base_doc):
    preflight(parse_recipe(base_doc), tokenizer=TokenizerInfo(TOKENIZER, 100278), checkpoint=checkpoint())


def test_matching_scratch_passes_preflight(scratch_doc):
    preflight(parse_recipe(scratch_doc), tokenizer=TokenizerInfo(TOKENIZER, 32000))


def test_base_preflight_needs_the_resolved_checkpoint(base_doc):
    assert "checkpoint_required" in blocked(base_doc, tokenizer=TokenizerInfo(TOKENIZER, 100278))


def test_base_tokenizer_mismatch_is_rejected(base_doc):
    """P3: same vocabulary size, different tokenizer: the silent-corruption case."""
    codes = blocked(
        base_doc,
        tokenizer=TokenizerInfo(OTHER_TOKENIZER, 100278),
        ckpt=checkpoint(),
    )
    assert "tokenizer_mismatch" in codes


def test_recipe_tokenizer_must_match_the_checkpoints(base_doc):
    """P3: the tokenizer on disk is right but the checkpoint was trained with another."""
    codes = blocked(
        base_doc,
        tokenizer=TokenizerInfo(TOKENIZER, 100278),
        ckpt=checkpoint(tokenizer_sha256=OTHER_TOKENIZER),
    )
    assert "tokenizer_mismatch" in codes


def test_resolved_revision_must_be_the_pinned_one(base_doc):
    """P5"""
    codes = blocked(base_doc, tokenizer=TokenizerInfo(TOKENIZER, 100278), ckpt=checkpoint(revision="b" * 40))
    assert "revision_mismatch" in codes


def test_pinned_architecture_must_match(base_doc):
    """P6"""
    base_doc["init"]["architecture_sha256"] = "9" * 64
    codes = blocked(base_doc, tokenizer=TokenizerInfo(TOKENIZER, 100278), ckpt=checkpoint())
    assert "architecture_mismatch" in codes


def test_checkpoint_license_must_be_allowed(base_doc):
    """P7"""
    codes = blocked(
        base_doc, tokenizer=TokenizerInfo(TOKENIZER, 100278), ckpt=checkpoint(license="LicenseRef-research-only")
    )
    assert "license_not_allowed" in codes


def test_upcycling_a_dense_checkpoint_passes(base_doc):
    """P8, P9"""
    base_doc["init"]["transforms"] = [UPCYCLE]
    preflight(parse_recipe(base_doc), tokenizer=TokenizerInfo(TOKENIZER, 100278), checkpoint=checkpoint())


def test_upcycling_an_moe_checkpoint_is_rejected(base_doc):
    """P9: never assume what family the weights are."""
    base_doc["init"]["transforms"] = [UPCYCLE]
    codes = blocked(base_doc, tokenizer=TokenizerInfo(TOKENIZER, 100278), ckpt=checkpoint(family="moe"))
    assert "architecture_mismatch" in codes


def test_scratch_vocab_must_match_the_tokenizer(scratch_doc):
    """P11"""
    assert "vocab_mismatch" in blocked(scratch_doc, tokenizer=TokenizerInfo(TOKENIZER, 50257))


def test_scratch_tokenizer_hash_must_match(scratch_doc):
    """P11: right size, wrong tokenizer."""
    assert "tokenizer_mismatch" in blocked(scratch_doc, tokenizer=TokenizerInfo(OTHER_TOKENIZER, 32000))
