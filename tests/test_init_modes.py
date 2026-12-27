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


def test_a_checkpoint_may_have_room_for_more_tokens_than_its_tokenizer_uses_but_not_fewer(base_doc):
    """Released models often keep spare rows in their embeddings."""
    preflight(parse_recipe(base_doc), tokenizer=TokenizerInfo(TOKENIZER, 100000), checkpoint=checkpoint())
    assert "vocab_mismatch" in blocked(base_doc, tokenizer=TokenizerInfo(TOKENIZER, 100279), ckpt=checkpoint())


def test_scratch_vocab_must_match_the_tokenizer(scratch_doc):
    """P11"""
    assert "vocab_mismatch" in blocked(scratch_doc, tokenizer=TokenizerInfo(TOKENIZER, 50257))


def test_scratch_tokenizer_hash_must_match(scratch_doc):
    """P11: right size, wrong tokenizer."""
    assert "tokenizer_mismatch" in blocked(scratch_doc, tokenizer=TokenizerInfo(OTHER_TOKENIZER, 32000))


# ------------------------------------------------------ strict fields, stages and gates

GATE = {"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.02}


def test_a_misspelt_field_is_rejected_not_ignored(base_doc):
    """P17: `licences` for `licenses` used to drop the allow-list, allowing every licence."""
    base_doc["data"]["licences"] = base_doc["data"].pop("licenses")
    with pytest.raises(ValidationError) as caught:
        parse_recipe(base_doc)
    assert "unknown_key" in caught.value.codes
    assert "data.licences" in str(caught.value) and "did you mean licenses?" in str(caught.value)


@pytest.mark.parametrize(
    "path",
    [
        ("bugdet",),
        ("init", "revison"),
        ("budget", "max_gpu_hrs"),
        ("abort", "loss_spike"),
        ("stages", 0, "max_seqlen"),
        ("stages", 0, "exit_gate", 0, "max_regresion"),
    ],
)
def test_unknown_fields_are_rejected_at_every_level(base_doc, path):
    """P17"""
    target = base_doc
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = 1
    assert "unknown_key" in invalid(base_doc)


def test_free_form_params_are_passed_through(base_doc, scratch_doc):
    """P17: `params` is the one place for backend-specific settings."""
    base_doc["stages"][0]["params"] = {"learning_rate": 2.0e-4, "lora_rank": 16}
    scratch_doc["init"]["blueprint"]["params"] = {"activation": "swiglu"}
    assert parse_recipe(base_doc).stages[0]["params"]["lora_rank"] == 16
    assert parse_recipe(scratch_doc).mode == "scratch"


def test_a_feature_that_is_not_implemented_is_refused_by_name(base_doc):
    """P18: accepting it would promise something the tool does not do."""
    base_doc["init"]["tokenizer_extension"] = {"add": ["<tool>"]}
    with pytest.raises(ValidationError) as caught:
        parse_recipe(base_doc)
    assert caught.value.codes == ("unsupported_feature",)


def test_recipe_licences_must_be_real_identifiers(base_doc):
    """M7"""
    base_doc["data"]["licenses"] = ["Apache-2.0", "creative commons"]
    assert "invalid_license" in invalid(base_doc)
    base_doc["data"]["licenses"] = ["apache-2.0"]
    assert parse_recipe(base_doc).license_policy.allowed == frozenset({"Apache-2.0"})


def test_every_stage_needs_an_exit_gate(base_doc):
    """C5, C6: a stage with no gate could never be promoted, or would be promoted unchecked."""
    del base_doc["stages"][0]["exit_gate"]
    assert "missing_exit_gate" in invalid(base_doc)
    base_doc["stages"][0]["exit_gate"] = []
    assert "missing_exit_gate" in invalid(base_doc)


@pytest.mark.parametrize(
    "gate",
    [
        {"metric": "eval_loss"},  # neither a floor nor a tolerance: it can never block
        {"floor": 0.5},
        {"metric": "eval_loss", "max_regression": -0.1},
        {"metric": "eval_loss", "floor": "high"},
        {"reward_metric": "reward", "verified_metric": "verified"},
        "eval_loss",
    ],
)
def test_a_gate_that_cannot_block_is_rejected(base_doc, gate):
    """C5"""
    base_doc["stages"][0]["exit_gate"] = [gate]
    assert "invalid_gate" in invalid(base_doc)


def test_a_stage_uses_the_recipes_abort_policy_unless_it_has_its_own_guardrail(base_doc):
    """C5"""
    base_doc["stages"].append(
        {"name": "long", "kind": "sft", "max_seq_len": 8192, "exit_gate": [GATE],
         "guardrail": {"loss_spike_factor": 2.0, "max_rollbacks": 1}}  # fmt: skip
    )
    recipe = parse_recipe(base_doc)
    assert recipe.guardrail("sft").loss_spike_factor == 3.0
    assert (recipe.guardrail("long").loss_spike_factor, recipe.guardrail("long").max_rollbacks) == (2.0, 1)
    base_doc["stages"][1]["guardrail"] = {"loss_spike_factor": 0.5}
    assert "invalid_guardrail" in invalid(base_doc)


def test_exit_gates_become_the_gates_that_promotion_evaluates(base_doc):
    """C5, G1, G9: what the recipe declares is what gets enforced."""
    from llmframework.gates import DivergenceGate, EvalReport, Gate, evaluate_promotion

    base_doc["stages"][0]["exit_gate"] = [
        GATE,
        {"metric": "schema_validity", "floor": 0.99},
        {"reward_metric": "train_reward", "verified_metric": "verified_success", "max_gap": 0.1},
    ]
    gates = parse_recipe(base_doc).gates("sft")
    assert gates == (
        Gate("eval_loss", higher_is_better=False, max_regression=0.02),
        Gate("schema_validity", floor=0.99),
        DivergenceGate("train_reward", "verified_success", 0.1),
    )
    baseline = EvalReport({"eval_loss": 2.0, "schema_validity": 0.995, "train_reward": 0.5, "verified_success": 0.4})
    worse = EvalReport({"eval_loss": 2.2, "schema_validity": 0.995, "train_reward": 0.5, "verified_success": 0.4})
    assert not evaluate_promotion(worse, baseline, gates).promoted


def test_stage_order_is_checked_in_the_recipe(base_doc):
    """C1, C3, C4: the curriculum rules apply to every recipe, not only when asked."""
    stage = base_doc["stages"][0]
    base_doc["stages"] = [stage, {**stage, "max_seq_len": 2048}, {**stage, "name": "big", "max_seq_len": 65536}]
    assert {"duplicate_stage", "context_not_monotonic", "context_growth_too_large"} <= set(invalid(base_doc))


def test_the_recipes_budget_is_the_runs_hard_limit(base_doc):
    """S5"""
    from llmframework.guardrails import Action

    budget = parse_recipe(base_doc).budget
    assert budget.check(gpu_hours=39.9, train_tokens=4.0e7) is Action.CONTINUE
    assert budget.check(gpu_hours=40.1, train_tokens=4.0e7) is Action.ABORT
    assert budget.check(gpu_hours=1.0, train_tokens=5.1e7) is Action.ABORT
