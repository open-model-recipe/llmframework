"""Data per stage and where a stage starts (SPEC §7 D7, §10.4 C7).

A recipe has one dataset unless a stage pins its own, and a stage starts from the one
before it unless it names another. Driven by the scripted backend of ``test_run``.
"""

import copy

import pytest
from conftest import write_jsonl
from test_run import FakeBackend

from llmframework.errors import PreflightError, ScheduleError, TamperError, ValidationError
from llmframework.manifest import build_manifest
from llmframework.recipe import parse_recipe
from llmframework.record import read_record
from llmframework.run import Dataset, run_recipe, run_stage

PARAMS = {"batch_size": 2, "max_steps": 4, "checkpoint_every": 4}


def stage(name, kind="sft", method="lora", **more):
    gate = [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.02}]
    return {"name": name, "kind": kind, "method": method, "max_seq_len": 4096, "exit_gate": gate,
            "params": dict(PARAMS), **more}  # fmt: skip


@pytest.fixture
def world(tmp_path, scratch_doc):
    """Two datasets in two folders, each with its own held-out set, and a recipe that pins the first."""

    class World:
        tmp = tmp_path
        doc = scratch_doc

    for name in ("first", "second"):
        root = tmp_path / name
        write_jsonl(root / "shards/train.jsonl", [f"{name} {n}" for n in range(12)])
        write_jsonl(root / "shards/eval.jsonl", [f"{name} held out {n}" for n in range(4)])
        train = build_manifest(root, [{"path": "shards/train.jsonl", "license": "Apache-2.0"}])
        held = build_manifest(root, [{"path": "shards/eval.jsonl", "license": "Apache-2.0"}])
        setattr(World, name, Dataset(train, root, held))
    scratch_doc["data"] = {"manifest": World.first.manifest.id, "licenses": ["Apache-2.0"]}
    scratch_doc["stages"] = [stage("one", "pretrain", "full"), stage("two", data={"manifest": World.second.manifest.id})]
    return World


def run(world, backend, out="run", **options):
    options.setdefault("datasets", [world.first, world.second])
    return run_recipe(parse_recipe(world.doc), backend=backend, out_dir=world.tmp / out, **options)


# ------------------------------------------------------------------ D7: data per stage

def test_each_stage_trains_on_the_data_it_pins(world):
    """D7: a stage's own manifest, or the recipe's when it names none."""
    backend = FakeBackend()
    result = run(world, backend)
    assert result.complete
    words = {name: {text.split()[0] for _, texts in steps for text in texts} for name, steps in backend.by_stage.items()}
    assert words == {"one": {"first"}, "two": {"second"}}
    starts = [read_record(stage.record)[0] for stage in result.stages]
    assert [start["manifest"] for start in starts] == [world.first.manifest.id, world.second.manifest.id]
    recipe = parse_recipe(world.doc)
    assert recipe.manifest_ids == (world.first.manifest.id, world.second.manifest.id)
    assert recipe.manifest_of("one") == recipe.manifest_id


def test_data_a_stage_pins_but_was_not_given_stops_the_recipe_before_any_training(world):
    """D7, B1: found before the first stage trains, not when the second one starts."""
    backend = FakeBackend()
    with pytest.raises(PreflightError, match="stage two") as caught:
        run(world, backend, datasets=[world.first, Dataset(world.first.eval_manifest, world.first.root)])
    assert caught.value.codes == ("manifest_mismatch",) and backend.seen == []
    with pytest.raises(PreflightError) as caught:  # one dataset: every stage is held to it
        run(world, backend, datasets=[], manifest=world.first.manifest, data_root=world.first.root)
    assert caught.value.codes == ("manifest_mismatch",) and backend.seen == []


def test_every_dataset_is_verified_before_any_training(world):
    """M2, D7: a shard of the second stage's data edited since its manifest was built."""
    backend = FakeBackend()
    shard = world.second.root / "shards/train.jsonl"
    shard.write_bytes(shard.read_bytes() + b"\n")
    with pytest.raises(TamperError) as caught:
        run(world, backend)
    assert caught.value.codes == ("shard_modified",) and backend.seen == []


def test_a_stage_given_alone_is_held_to_the_manifest_it_pins(world):
    """D7: ``run_stage`` takes the stage's own data."""
    recipe = parse_recipe({**world.doc, "stages": [world.doc["stages"][1]]})
    with pytest.raises(PreflightError) as caught:
        run_stage(recipe, "two", backend=FakeBackend(), manifest=world.first.manifest, data_root=world.first.root,
                  out_dir=world.tmp / "alone")  # fmt: skip
    assert caught.value.codes == ("manifest_mismatch",)
    result = run_stage(recipe, "two", backend=FakeBackend(), manifest=world.second.manifest, data_root=world.second.root,
                       out_dir=world.tmp / "alone", eval_manifest=world.second.eval_manifest)  # fmt: skip
    assert result.status == "promoted"


@pytest.mark.parametrize("data, code", [({"manifest": "data/train"}, "unpinned_manifest"), ({}, "unpinned_manifest"),
                                        ("first", "unpinned_manifest")])  # fmt: skip
def test_a_stages_data_is_pinned_like_the_recipes(world, data, code):
    """P16, D7: a manifest id, never a path or a name."""
    world.doc["stages"][1]["data"] = data
    with pytest.raises(ValidationError) as caught:
        parse_recipe(world.doc)
    assert code in caught.value.codes


def test_the_data_must_be_given_one_way_or_the_other(world):
    with pytest.raises(ValueError):
        run(world, FakeBackend(), datasets=[])
    with pytest.raises(ValueError):
        run(world, FakeBackend(), eval_manifest=world.first.eval_manifest)


# ------------------------------------------------------------------ C7: where a stage starts

def test_a_stage_starts_from_the_stage_it_names(world):
    """C7: a branch. The third stage carries on from the first, not from the one before it."""
    world.doc["stages"] = [stage("one", "pretrain", "full"), stage("side"), stage("main", starts_from="one"),
                           stage("fresh", "pretrain", "full", starts_from="init")]  # fmt: skip
    backend = FakeBackend()
    result = run(world, backend, datasets=[world.first])
    assert result.complete
    exported = {stage.stage: stage.exported for stage in result.stages}
    assert dict(backend.origins) == {"one": None, "side": exported["one"], "main": exported["one"], "fresh": None}
    assert result.checkpoint == exported["fresh"], "the recipe's checkpoint is its last stage's"
    recipe = parse_recipe(world.doc)
    assert [recipe.start_of(name) for name in ("one", "side", "main", "fresh")] == [None, "one", "one", None]


def test_a_stage_that_starts_from_init_takes_no_checkpoint(world):
    """C6, C7: given alone, a stage is refused the wrong starting point either way."""
    world.doc["stages"] = [stage("one", "pretrain", "full"), stage("fresh", "pretrain", "full", starts_from="init"),
                           stage("next", starts_from="one")]  # fmt: skip
    recipe, data = parse_recipe(world.doc), world.first
    with pytest.raises(ScheduleError) as caught:
        run_stage(recipe, "fresh", backend=FakeBackend(), manifest=data.manifest, data_root=data.root,
                  out_dir=world.tmp / "fresh", origin=world.tmp)  # fmt: skip
    assert caught.value.codes == ("unexpected_origin",)
    with pytest.raises(ScheduleError, match="promoted checkpoint of one") as caught:
        run_stage(recipe, "next", backend=FakeBackend(), manifest=data.manifest, data_root=data.root,
                  out_dir=world.tmp / "next")  # fmt: skip
    assert caught.value.codes == ("stage_skipped",)
    result = run_stage(recipe, "fresh", backend=FakeBackend(), manifest=data.manifest, data_root=data.root,
                       out_dir=world.tmp / "fresh", eval_manifest=data.eval_manifest)  # fmt: skip
    assert result.status == "promoted"


@pytest.mark.parametrize("start", ["later", "main", "nowhere", 3])
def test_a_stage_can_only_start_from_an_earlier_stage(world, start):
    """C7: not from itself, a later stage, or a stage that does not exist."""
    world.doc["stages"] = [stage("one", "pretrain", "full"), stage("main", starts_from=start), stage("later")]
    with pytest.raises(ValidationError) as caught:
        parse_recipe(world.doc)
    assert "unknown_start" in caught.value.codes


def test_no_stage_is_called_init(world):
    world.doc["stages"] = [stage("init", "pretrain", "full")]
    with pytest.raises(ValidationError) as caught:
        parse_recipe(world.doc)
    assert "reserved_name" in caught.value.codes


def test_a_reward_model_is_a_branch_not_a_step_on_the_way(world):
    """B17, C7: nothing starts from a scorer, but the recipe can go on from the stage before it."""
    stages = [stage("sft"), stage("scorer", "reward_model"), stage("dpo", "dpo")]
    with pytest.raises(ValidationError, match="starts_from") as caught:
        parse_recipe({**world.doc, "stages": stages})
    assert "starts_from_scorer" in caught.value.codes
    explicit = copy.deepcopy(stages)
    explicit[2]["starts_from"] = "scorer"
    with pytest.raises(ValidationError) as caught:
        parse_recipe({**world.doc, "stages": explicit})
    assert "starts_from_scorer" in caught.value.codes
    stages[2]["starts_from"] = "sft"
    assert parse_recipe({**world.doc, "stages": stages}).start_of("dpo") == "sft"


def test_context_is_compared_with_the_stage_a_stage_starts_from(world):
    """C1, C7: a branch may be shorter than its sibling, but not than the stage it starts from."""
    stages = [stage("one", "pretrain", "full"), stage("long"), stage("short", starts_from="one")]
    stages[0]["max_seq_len"], stages[1]["max_seq_len"], stages[2]["max_seq_len"] = 1024, 4096, 2048
    parse_recipe({**world.doc, "stages": stages})
    stages[2]["max_seq_len"] = 512
    with pytest.raises(ValidationError) as caught:
        parse_recipe({**world.doc, "stages": stages})
    assert "context_not_monotonic" in caught.value.codes
