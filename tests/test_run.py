"""The run loop and the run record, driven by a scripted backend (SPEC §8, §12: A1–A3, B1–B8).

No training library is involved: the fake backend reports whatever losses a test scripts,
which is exactly the point. Every decision under test is made by the core.
"""

import json
import math

import pytest
from conftest import TOKENIZER, write_jsonl

from llmframework.backends.base import Event, ProbeResult, stage_needs, tree_sha256
from llmframework.errors import BackendError, PreflightError, ResumeError, ScheduleError, TamperError, ValidationError
from llmframework.manifest import build_manifest
from llmframework.recipe import CheckpointInfo, TokenizerInfo, parse_recipe
from llmframework.record import RunRecord, read_record
from llmframework.run import check_probe, plan_stage, run_recipe, run_stage

ALL = frozenset({"base", "scratch", "dense", "full", "lora", "sft", "pretrain"})


class FakeBackend:
    """Reports scripted losses and writes real (tiny) checkpoint directories."""

    name = "fake"

    def __init__(self, losses=None, capabilities=ALL, crash_at=None, vocab=32000, eval_loss=None):
        self.losses = losses or (lambda step, scale: 3.0 - 0.01 * step)
        self._capabilities, self.crash_at, self.vocab = capabilities, crash_at, vocab
        self.eval_loss = eval_loss or (lambda checkpoint: 2.0 if checkpoint is None else 1.0)
        self.seen, self.starts, self.saved = [], [], []
        self.origins, self.evaluated, self.by_stage = [], [], {}

    def capabilities(self):
        return self._capabilities

    def versions(self):
        return {"fake": "1.0"}

    def describe_tokenizer(self, recipe):
        return TokenizerInfo(TOKENIZER, self.vocab)

    def describe_checkpoint(self, ref, revision):
        return CheckpointInfo(ref, revision, TOKENIZER, self.vocab, "dense", "3" * 64, "Apache-2.0", 8192)

    def render(self, recipe, stage, out_dir, *, origin=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "fake.json").write_text(json.dumps({"stage": stage["name"]}), encoding="utf-8")
        return [out_dir / "fake.json"]

    def probe(self, recipe, stage, data, steps, *, origin=None):
        return ProbeResult(peak_vram_gib=23.5, tokens_per_second=1000.0, steps=steps)

    def train(self, recipe, stage, data, start, *, out_dir, total_steps, checkpoint_every, origin=None):
        self.starts.append(start)
        self.origins.append((stage["name"], origin))
        for step in range(start.step, total_steps):
            if self.crash_at in (step, (stage["name"], step)):
                self.crash_at = None
                raise KeyboardInterrupt
            texts = tuple(record["text"] for record in data.records(step))
            self.seen.append((step, texts))
            self.by_stage.setdefault(stage["name"], []).append((step, texts))
            yield Event(step, "loss", {"loss": self.losses(step, start.lr_scale), "tokens": 10 * len(texts)})
            if (step + 1) % checkpoint_every == 0 or step + 1 == total_steps:
                path = out_dir / f"step-{step + 1}"
                path.mkdir(parents=True, exist_ok=True)
                (path / "weights.txt").write_text(f"{step + 1} {start.lr_scale}", encoding="utf-8")
                self.saved.append(step + 1)
                yield Event(step + 1, "checkpoint", {"path": str(path)})
        yield Event(total_steps, "done", {"path": str(out_dir / f"step-{total_steps}")})

    def evaluate(self, recipe, stage, checkpoint, records, *, origin=None):
        assert len(list(records)) > 0
        self.evaluated.append((stage["name"], "start" if checkpoint is None else "result", origin))
        return {"eval_loss": self.eval_loss(checkpoint)}

    def export(self, checkpoint, out_dir):
        out_dir.mkdir(parents=True)
        (out_dir / "model.txt").write_text((checkpoint / "weights.txt").read_text(encoding="utf-8"), encoding="utf-8")
        return CheckpointInfo(out_dir.name, tree_sha256(out_dir)[:40], TOKENIZER, self.vocab, "dense", "3" * 64, "UNKNOWN", 8192)


@pytest.fixture
def world(tmp_path, scratch_doc):
    """Twenty training records, four held-out records, and a recipe that pins the training data."""
    root = tmp_path / "data"
    write_jsonl(root / "shards/train.jsonl", [f"train {n}" for n in range(20)])
    write_jsonl(root / "shards/eval.jsonl", [f"held out {n}" for n in range(4)])
    manifest = build_manifest(root, [{"path": "shards/train.jsonl", "license": "Apache-2.0"}])
    held_out = build_manifest(root, [{"path": "shards/eval.jsonl", "license": "Apache-2.0"}])
    scratch_doc["data"] = {"manifest": manifest.id, "licenses": ["Apache-2.0"]}
    scratch_doc["stages"][0].update(method="full", params={"batch_size": 2, "max_steps": 10, "checkpoint_every": 4})

    def run(backend, doc=scratch_doc, out="run", evaluate=True, **options):
        options.setdefault("eval_manifest", held_out if evaluate else None)
        return run_stage(parse_recipe(doc), "sft", backend=backend, manifest=options.pop("manifest", manifest),
                         data_root=root, out_dir=tmp_path / out, **options)  # fmt: skip

    run.doc, run.root, run.manifest, run.held_out, run.tmp = scratch_doc, root, manifest, held_out, tmp_path
    return run


def kinds(result):
    return [entry["kind"] for entry in read_record(result.record)]


# ------------------------------------------------------------------ a clean run

def test_a_clean_run_trains_every_step_and_is_promoted(world):
    backend = FakeBackend()
    result = world(backend)
    assert (result.status, result.steps, result.rollbacks) == ("promoted", 10, 0)
    assert [step for step, _ in result.losses] == list(range(10))
    assert backend.saved == [4, 8, 10] and result.checkpoint.name == "step-10"
    assert result.train_tokens == 10 * 2 * 10
    assert kinds(result) == ["start", "checkpoint", "checkpoint", "checkpoint", "gate", "export", "end"]
    assert result.exported == world.tmp / "run" / "export" and (result.exported / "model.txt").exists()


def test_the_backend_is_fed_the_cores_data_order(world):
    """D1, D3: the order is the loader's, and one epoch uses every record once."""
    first, second = FakeBackend(), FakeBackend()
    world(first, out="one")
    world(second, out="two")
    assert first.seen == second.seen
    assert sorted(text for _, texts in first.seen for text in texts) == sorted(f"train {n}" for n in range(20))


def test_the_record_says_what_ran(world):
    """A2: enough to reproduce the run and to check the gate decision."""
    result = world(FakeBackend())
    entries = read_record(result.record)
    start, gate = entries[0], next(entry for entry in entries if entry["kind"] == "gate")
    recipe = parse_recipe(world.doc)
    assert (start["recipe"], start["manifest"], start["stage"]) == (recipe.hash, world.manifest.id, "sft")
    assert start["backend"] == {"name": "fake", "versions": {"fake": "1.0"}}
    assert start["tokenizer"]["sha256"] == TOKENIZER and list(start["config"]) == ["fake.json"]
    assert gate["promoted"] and gate["checkpoint"] == tree_sha256(result.checkpoint)
    assert gate["candidate"] == {"eval_loss": 1.0} and gate["baseline"] == {"eval_loss": 2.0}
    assert gate["locks"] == {"eval_set": world.held_out.id}


# ------------------------------------------------------------------ before any compute

def test_a_backend_is_never_asked_for_what_it_does_not_declare(world):
    """B1"""
    backend = FakeBackend(capabilities=frozenset({"base", "dense", "lora", "sft"}))
    with pytest.raises(PreflightError) as caught:
        world(backend)
    assert set(caught.value.codes) == {"backend_cannot:scratch", "backend_cannot:full"}
    assert backend.starts == [] and not (world.tmp / "run").exists()


def test_what_a_stage_needs(base_doc, scratch_doc):
    """B1: with no method given, a base checkpoint is adapted with LoRA and a new model is trained in full."""
    del base_doc["stages"][0]["method"], scratch_doc["stages"][0]["method"]
    base, scratch = parse_recipe(base_doc), parse_recipe(scratch_doc)
    assert stage_needs(base, base.stages[0]) == {"base", "dense", "lora", "sft"}
    assert stage_needs(scratch, scratch.stages[0]) == {"scratch", "dense", "full", "sft"}
    base_doc["init"]["transforms"] = [{"kind": "moe_upcycle", "acknowledge": "architecture-change", "experts": 8}]
    base_doc["stages"][0]["method"] = "qlora"
    upcycled = parse_recipe(base_doc)
    assert stage_needs(upcycled, upcycled.stages[0]) == {"base", "moe", "qlora", "sft", "moe_upcycle"}


def test_the_run_refuses_data_the_recipe_did_not_pin(world):
    """B2, P16"""
    other = build_manifest(world.root, [{"path": "shards/eval.jsonl", "license": "Apache-2.0"}])
    with pytest.raises(PreflightError) as caught:
        world(FakeBackend(), manifest=other)
    assert "manifest_mismatch" in caught.value.codes


def test_the_run_refuses_shards_edited_since_the_manifest_was_built(world):
    """B2, M2"""
    shard = world.root / "shards/train.jsonl"
    shard.write_bytes(shard.read_bytes().replace(b"train 3", b"trick 3"))
    backend = FakeBackend()
    with pytest.raises(TamperError) as caught:
        world(backend)
    assert "shard_modified" in caught.value.codes and backend.starts == []


def test_recipe_and_tokenizer_disagreements_are_reported_together(world):
    """B1, P11: one error, every problem."""
    backend = FakeBackend(vocab=50000, capabilities=ALL - {"full"})
    with pytest.raises(PreflightError) as caught:
        world(backend)
    assert set(caught.value.codes) == {"vocab_mismatch", "backend_cannot:full"}


def test_a_base_recipe_is_checked_against_the_checkpoint_the_backend_resolved(world, base_doc):
    """P5: the backend reports what it found; the core compares it with the pin."""
    base_doc["data"] = world.doc["data"]
    base_doc["stages"][0]["params"] = {"batch_size": 2, "max_steps": 4}

    class Moved(FakeBackend):
        def describe_checkpoint(self, ref, revision):
            return CheckpointInfo(ref, "f" * 40, TOKENIZER, 32000, "dense", "3" * 64, "Apache-2.0", 8192)

    assert world(FakeBackend(), doc=base_doc, out="ok").status == "promoted"
    with pytest.raises(PreflightError) as caught:
        world(Moved(), doc=base_doc, out="moved")
    assert "revision_mismatch" in caught.value.codes


@pytest.mark.parametrize("params", [{"batch_size": 0}, {"max_steps": 2.5}, {"epochs": 0}, {"checkpoint_every": "often"}])
def test_run_length_settings_are_validated(world, params):
    world.doc["stages"][0]["params"] = params
    with pytest.raises(ValidationError) as caught:
        world(FakeBackend())
    assert caught.value.codes == ("invalid_param",)


def test_a_stage_runs_for_one_epoch_unless_told_otherwise():
    assert plan_stage({"params": {"batch_size": 2}}, steps_per_epoch=10).total_steps == 10
    assert plan_stage({"params": {"epochs": 2.5}}, steps_per_epoch=10).total_steps == 25
    assert plan_stage({"params": {"epochs": 3, "max_steps": 7}}, steps_per_epoch=10).total_steps == 7
    assert plan_stage({}, steps_per_epoch=10).checkpoint_every == 10


def test_a_probe_that_leaves_no_headroom_blocks_the_run(world):
    """§4.3: measured before training, not discovered an hour in."""
    backend = FakeBackend()
    with pytest.raises(PreflightError) as caught:
        world(backend, probe_steps=3, hardware={"name": "24 GiB card", "vram_gib": 24.0})
    assert caught.value.codes == ("probe_exceeds_vram",) and backend.starts == []
    assert world(backend, probe_steps=3, hardware={"vram_gib": 48.0}).status == "promoted"
    check_probe(ProbeResult(None, 10.0, 3), vram_gib=24.0)  # a CPU reports no memory: nothing to block on


# ------------------------------------------------------------------ guardrails

def test_a_loss_spike_rolls_back_to_the_last_checkpoint_and_lowers_the_learning_rate(world):
    """B4, S2: the spike at step 6 goes away once the learning rate is halved."""
    backend = FakeBackend(losses=lambda step, scale: 50.0 if step == 6 and scale == 1.0 else 3.0)
    result = world(backend)
    assert (result.status, result.rollbacks, result.steps) == ("promoted", 1, 10)
    assert [(s.step, s.lr_scale) for s in backend.starts] == [(0, 1.0), (4, 0.5)]
    assert backend.starts[1].checkpoint.endswith("step-4")
    assert [step for step, _ in result.losses] == list(range(10)), "each step is kept once"

    entries = read_record(result.record)
    guardrail = next(e for e in entries if e["kind"] == "guardrail")
    rollback = next(e for e in entries if e["kind"] == "rollback")
    assert (guardrail["step"], guardrail["reason"], guardrail["action"]) == (6, "loss_spike", "rollback")
    assert (rollback["step"], rollback["change"]) == (4, {"lr_scale": 0.5})


def test_the_rolled_back_steps_see_the_same_data_again(world):
    """B4, D2: a rollback restores the data position, not just the weights."""
    backend = FakeBackend(losses=lambda step, scale: 50.0 if step == 6 and scale == 1.0 else 3.0)
    world(backend)
    by_step = {}
    for step, texts in backend.seen:
        assert by_step.setdefault(step, texts) == texts
    assert [step for step, _ in backend.seen] == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9]


def test_a_rollback_before_the_first_checkpoint_starts_again_from_the_beginning(world):
    backend = FakeBackend(losses=lambda step, scale: math.nan if step == 2 and scale == 1.0 else 3.0)
    result = world(backend)
    assert result.status == "promoted"
    assert [(s.step, s.checkpoint, s.lr_scale) for s in backend.starts] == [(0, None, 1.0), (0, None, 0.5)]


def test_a_run_that_keeps_failing_is_aborted_and_never_promoted(world):
    """S3: two rollbacks by default, then the run stops. The learning rate halves each time."""
    backend = FakeBackend(losses=lambda step, scale: 50.0 if step == 6 else 3.0)
    result = world(backend)
    assert (result.status, result.reason, result.rollbacks) == ("aborted", "loss_spike", 2)
    assert result.decision is None and result.checkpoint.name == "step-4" and result.steps == 4
    assert [s.lr_scale for s in backend.starts] == [1.0, 0.5, 0.25]
    entries = read_record(result.record)
    assert entries[-1]["kind"] == "end" and entries[-1]["status"] == "aborted"
    assert "gate" not in kinds(result)


def test_on_nan_abort_stops_at_the_first_non_finite_loss(world):
    """P15"""
    world.doc["abort"]["on_nan"] = "abort"
    backend = FakeBackend(losses=lambda step, scale: math.inf if step == 5 else 3.0)
    result = world(backend)
    assert (result.status, result.reason, len(backend.starts)) == ("aborted", "non_finite_loss", 1)
    guardrail = next(e for e in read_record(result.record) if e["kind"] == "guardrail")
    assert guardrail["loss"] == "inf", "the record stays valid JSON"


def test_a_bad_step_is_never_checkpointed(world):
    """B3: the step that fails is the last of a checkpoint interval; nothing is saved for it."""
    backend = FakeBackend(losses=lambda step, scale: 50.0 if step == 7 else 3.0)
    world(backend)
    assert 8 not in backend.saved


def test_a_checkpoint_is_only_trusted_once_the_next_step_confirms_it(world):
    """B3: the loss at step 4 is computed with the weights saved at step 4. If it spikes,
    that checkpoint holds the damage and the rollback must go further back."""
    backend = FakeBackend(losses=lambda step, scale: 50.0 if step == 4 and scale == 1.0 else 3.0)
    result = world(backend)
    assert result.status == "promoted"
    assert [(s.step, s.checkpoint) for s in backend.starts] == [(0, None), (0, None)]
    rollback = next(e for e in read_record(result.record) if e["kind"] == "rollback")
    assert rollback["step"] == 0 and rollback["path"] is None


def test_a_stages_own_guardrail_is_the_one_enforced(world):
    """C5"""
    world.doc["stages"][0]["guardrail"] = {"loss_spike_factor": 1.5, "max_rollbacks": 0}
    result = world(FakeBackend(losses=lambda step, scale: 6.0 if step == 3 else 3.0))
    assert (result.status, result.rollbacks) == ("aborted", 0)


# ------------------------------------------------------------------ budget

def test_the_run_stops_when_the_token_budget_is_spent(world):
    """B5, S5: 20 tokens a step against a budget of 110."""
    world.doc["budget"] = {"max_train_tokens": 110}
    result = world(FakeBackend())
    assert (result.status, result.reason, result.train_tokens) == ("budget_exhausted", "budget", 120)
    assert result.decision is None and result.checkpoint.name == "step-4"
    assert kinds(result)[-2:] == ["budget", "end"]


def test_the_run_stops_when_the_time_budget_is_spent(world):
    """B5: half an hour a step on two devices is one GPU-hour a step."""
    world.doc["budget"] = {"max_gpu_hours": 3.5}
    ticks = iter(range(0, 10**6, 1800))
    result = world(FakeBackend(), devices=2, clock=lambda: next(ticks))
    assert result.status == "budget_exhausted" and len(result.losses) == 4


def test_rolled_back_work_still_counts_against_the_budget(world):
    """B5: compute that was thrown away was still spent."""
    backend = FakeBackend(losses=lambda step, scale: 50.0 if step == 6 and scale == 1.0 else 3.0)
    assert world(backend).train_tokens == 20 * 13


# ------------------------------------------------------------------ the exit gate

def test_without_an_evaluation_set_nothing_is_promoted(world):
    """B6, G3: a gate that cannot be established blocks."""
    result = world(FakeBackend(), evaluate=False)
    assert result.status == "blocked" and result.steps == 10
    assert [(f.metric, f.reason) for f in result.decision.failures] == [("eval_loss", "missing")]


def test_a_checkpoint_worse_than_where_it_started_is_blocked(world):
    """B6, G1: the baseline is the recipe's starting point, on the same evaluation set."""
    result = world(FakeBackend(eval_loss=lambda checkpoint: 2.0 if checkpoint is None else 2.5))
    assert result.status == "blocked"
    assert [(f.metric, f.reason) for f in result.decision.failures] == [("eval_loss", "regression")]


def test_evaluating_on_training_data_blocks_promotion(world):
    """B8, G8: a held-out set that shares a shard with the training data is not held out."""
    result = world(FakeBackend(), eval_manifest=world.manifest)
    assert result.status == "blocked"
    assert [(f.metric, f.reason) for f in result.decision.failures] == [("eval_overlaps_training", "integrity")]


def test_an_evaluation_set_edited_on_disk_is_refused(world):
    """B8, M2"""
    shard = world.root / "shards/eval.jsonl"
    shard.write_bytes(shard.read_bytes().replace(b"held out 0", b"easy one 0"))
    with pytest.raises(TamperError):
        world(FakeBackend())


# ------------------------------------------------------------------ resume

def test_a_crashed_run_resumes_from_its_last_checkpoint_with_the_same_data(world):
    """B7, D2: the resumed run feeds exactly what an uninterrupted run would have."""
    whole = FakeBackend()
    world(whole, out="whole")

    crashing = FakeBackend(crash_at=6)
    with pytest.raises(KeyboardInterrupt):
        world(crashing)
    resumed = FakeBackend()
    result = world(resumed, resume=True)

    assert (result.status, result.steps) == ("promoted", 10)
    assert resumed.starts[0].step == 4 and resumed.starts[0].checkpoint.endswith("step-4")
    assert resumed.seen == [entry for entry in whole.seen if entry[0] >= 4]
    # Spend recorded when checkpoint 4 was confirmed (five steps), plus the six steps run after resuming.
    assert result.train_tokens == 20 * 5 + 20 * 6
    assert kinds(result) == ["start", "checkpoint", "resume", "checkpoint", "checkpoint", "gate", "export", "end"]


def test_rollbacks_used_before_a_crash_still_count_after_it(world):
    """B7, S3: resuming does not hand out a fresh allowance."""
    spiky = lambda step, scale: 50.0 if step in (1, 5) and scale == 1.0 else 3.0  # noqa: E731
    world.doc["stages"][0]["guardrail"] = {"loss_spike_factor": 3.0, "max_rollbacks": 1}
    with pytest.raises(KeyboardInterrupt):
        world(FakeBackend(losses=spiky, crash_at=3))
    result = world(FakeBackend(losses=lambda step, scale: 50.0 if step == 5 else 3.0), resume=True)
    assert (result.status, result.rollbacks) == ("aborted", 1)


def test_an_existing_run_is_never_overwritten(world):
    """A3"""
    world(FakeBackend())
    with pytest.raises(ResumeError) as caught:
        world(FakeBackend())
    assert caught.value.codes == ("run_exists",)
    with pytest.raises(ResumeError) as caught:
        world(FakeBackend(), resume=True)
    assert caught.value.codes == ("already_finished",)


def test_a_run_is_only_resumed_by_the_recipe_that_started_it(world):
    """B7"""
    with pytest.raises(KeyboardInterrupt):
        world(FakeBackend(crash_at=6))
    world.doc["stages"][0]["params"]["max_steps"] = 500
    with pytest.raises(ResumeError) as caught:
        world(FakeBackend(), resume=True)
    assert caught.value.codes == ("recipe_mismatch",)


# ------------------------------------------------------------------ several stages

@pytest.fixture
def chain(world):
    """The same world with a two-stage recipe: pretrain in full, then LoRA."""
    params = {"batch_size": 2, "max_steps": 10, "checkpoint_every": 4}
    gate = world.doc["stages"][0]["exit_gate"]
    world.doc["stages"] = [
        {"name": "pretrain", "kind": "pretrain", "method": "full", "max_seq_len": 4096, "exit_gate": gate, "params": params},
        {"name": "sft", "kind": "sft", "method": "lora", "max_seq_len": 4096, "exit_gate": gate, "params": dict(params)},
    ]

    def run(backend, out="chain", **options):
        options.setdefault("eval_manifest", world.held_out)
        return run_recipe(parse_recipe(world.doc), backend=backend, manifest=world.manifest, data_root=world.root,
                          out_dir=world.tmp / out, **options)  # fmt: skip

    run.doc, run.tmp, run.world = world.doc, world.tmp, world
    return run


def test_each_stage_starts_from_the_checkpoint_the_previous_one_promoted(chain):
    """B9, C6: the hand-over is the exported checkpoint, and its hash is in both records."""
    backend = FakeBackend()
    result = chain(backend)
    first, second = chain.tmp / "chain/01-pretrain", chain.tmp / "chain/02-sft"
    assert result.complete and result.status == "promoted" and [s.stage for s in result.stages] == ["pretrain", "sft"]
    assert backend.origins == [("pretrain", None), ("sft", first / "export")]
    assert result.checkpoint == second / "export"

    handed_over = next(e for e in read_record(first / "record.jsonl") if e["kind"] == "export")["sha256"]
    start = read_record(second / "record.jsonl")[0]
    assert start["origin"] == handed_over == tree_sha256(first / "export") and start["stage_index"] == 1
    # A stage is judged against where it started: the previous stage's result, not the recipe's init.
    assert backend.evaluated == [("pretrain", "start", None), ("pretrain", "result", None),
                                 ("sft", "start", first / "export"), ("sft", "result", first / "export")]  # fmt: skip


def test_a_stage_that_is_not_promoted_ends_the_recipe(chain):
    """C6: the next stage never runs on a checkpoint that failed its gate."""
    backend = FakeBackend(eval_loss=lambda checkpoint: 2.0 if checkpoint is None else 2.5)
    result = chain(backend)
    assert (result.status, result.complete, result.checkpoint) == ("blocked", False, None)
    assert [name for name, _ in backend.origins] == ["pretrain"] and not (chain.tmp / "chain/02-sft").exists()


def test_a_later_stage_cannot_be_run_without_its_starting_checkpoint(chain):
    """C6"""
    recipe = parse_recipe(chain.doc)
    common = dict(backend=FakeBackend(), manifest=chain.world.manifest, data_root=chain.world.root)
    with pytest.raises(ScheduleError) as caught:
        run_stage(recipe, "sft", out_dir=chain.tmp / "alone", **common)
    assert caught.value.codes == ("stage_skipped",)
    with pytest.raises(ScheduleError) as caught:
        run_stage(recipe, "pretrain", out_dir=chain.tmp / "first", origin=chain.tmp, **common)
    assert caught.value.codes == ("unexpected_origin",)


def test_every_stage_is_checked_before_the_first_one_trains(chain):
    """B1: a problem with the last stage is found before any compute is spent on the first."""
    chain.doc["stages"][1]["method"] = "qlora"
    backend = FakeBackend()
    with pytest.raises(PreflightError) as caught:
        chain(backend)
    assert caught.value.codes == ("backend_cannot:qlora",) and backend.starts == []


def test_all_stages_draw_on_one_budget(chain):
    """B5: 200 tokens go on the first stage, so the second is stopped once the total passes 300."""
    chain.doc["budget"] = {"max_train_tokens": 300}
    result = chain(FakeBackend())
    assert [s.status for s in result.stages] == ["promoted", "budget_exhausted"]
    assert [s.train_tokens for s in result.stages] == [200, 120] and not result.complete
    assert result.checkpoint == chain.tmp / "chain/01-pretrain/export", "the last promoted checkpoint is still there"


def test_each_stage_shuffles_the_data_differently(chain):
    """D1: reproducible, but not the same order twice."""
    backend = FakeBackend()
    chain(backend)
    assert backend.by_stage["pretrain"] != backend.by_stage["sft"]
    again = FakeBackend()
    chain(again, out="again")
    assert again.by_stage == backend.by_stage


def test_stages_can_use_different_backends(chain):
    """§12: the exported checkpoint is the hand-over between engines."""
    pretrainer, tuner = FakeBackend(), FakeBackend()
    result = chain({"pretrain": pretrainer, "sft": tuner})
    assert result.complete
    assert [name for name, _ in pretrainer.origins] == ["pretrain"] and [name for name, _ in tuner.origins] == ["sft"]
    with pytest.raises(PreflightError) as caught:
        chain({"pretrain": pretrainer}, out="half")
    assert caught.value.codes == ("no_backend",)


def test_a_recipe_resumes_in_the_stage_where_it_stopped(chain):
    """B7: finished stages are not run again; their exported checkpoint is handed on."""
    with pytest.raises(KeyboardInterrupt):
        chain(FakeBackend(crash_at=("sft", 6)))
    with pytest.raises(ResumeError) as caught:
        chain(FakeBackend())
    assert caught.value.codes == ("run_exists",)

    backend = FakeBackend()
    result = chain(backend, resume=True)
    assert result.complete and [s.stage for s in result.stages] == ["pretrain", "sft"]
    assert backend.origins == [("sft", chain.tmp / "chain/01-pretrain/export")]
    assert backend.starts[0].step == 4
    assert result.stages[0].steps == 10 and result.stages[0].decision.promoted, "rebuilt from the first stage's record"

    idle = FakeBackend()
    assert chain(idle, resume=True).complete and idle.starts == [], "a finished recipe has nothing left to run"


def test_a_promoted_checkpoint_changed_on_disk_is_not_handed_on(chain):
    """B9: the next stage starts from what was promoted, or not at all."""
    with pytest.raises(KeyboardInterrupt):
        chain(FakeBackend(crash_at=("sft", 6)))
    (chain.tmp / "chain/01-pretrain/export/model.txt").write_text("something else", encoding="utf-8")
    backend = FakeBackend()
    with pytest.raises(TamperError) as caught:
        chain(backend, resume=True)
    assert caught.value.codes == ("checkpoint_modified",) and backend.starts == []


def test_a_stage_is_only_resumed_from_the_checkpoint_it_started_from(chain):
    """B7"""
    recipe = parse_recipe(chain.doc)
    one, other = chain.tmp / "one", chain.tmp / "other"
    for directory, text in ((one, "a"), (other, "b")):
        directory.mkdir()
        (directory / "model.txt").write_text(text, encoding="utf-8")
    common = dict(manifest=chain.world.manifest, data_root=chain.world.root, out_dir=chain.tmp / "stage")
    with pytest.raises(KeyboardInterrupt):
        run_stage(recipe, "sft", backend=FakeBackend(crash_at=6), origin=one, **common)
    with pytest.raises(ResumeError) as caught:
        run_stage(recipe, "sft", backend=FakeBackend(), origin=other, resume=True, **common)
    assert caught.value.codes == ("origin_mismatch",)


# ------------------------------------------------------------------ the record itself

def test_an_edited_record_is_detected(world, tmp_path):
    """A1: flipping the gate decision breaks the chain."""
    result = world(FakeBackend(eval_loss=lambda checkpoint: 2.0 if checkpoint is None else 2.5))
    text = result.record.read_text(encoding="utf-8")
    assert '"promoted":false' in text
    result.record.write_text(text.replace('"promoted":false', '"promoted":true'), encoding="utf-8")
    with pytest.raises(TamperError) as caught:
        read_record(result.record)
    assert caught.value.codes == ("record_modified",)


def test_a_removed_or_reordered_entry_is_detected(tmp_path):
    """A1"""
    record = RunRecord(tmp_path / "record.jsonl")
    for step in range(4):
        record.append("checkpoint", step=step)
    lines = record.path.read_bytes().splitlines(keepends=True)
    for damaged in (lines[:1] + lines[2:], [lines[1], lines[0], *lines[2:]], lines[1:]):
        record.path.write_bytes(b"".join(damaged))
        with pytest.raises(TamperError):
            read_record(record.path)


def test_a_record_is_continued_not_restarted(tmp_path):
    """A1, A3"""
    first = RunRecord(tmp_path / "record.jsonl")
    first.append("start", recipe="r")
    again = RunRecord(tmp_path / "record.jsonl")
    again.append("end", status="promoted")
    entries = read_record(tmp_path / "record.jsonl")
    assert [(e["seq"], e["kind"]) for e in entries] == [(0, "start"), (1, "end")] and again.head != first.head
    with pytest.raises(ValueError):
        again.append("end", seq=7)


# ------------------------------------------------------------------ mixture-of-experts (S4, S6)

class RoutedBackend(FakeBackend):
    """The scripted backend for a mixture-of-experts model: it also reports an expert load."""

    def __init__(self, load=None, **options):
        super().__init__(capabilities=ALL | {"moe"}, **options)
        self.load = load

    def train(self, *args, **options):
        scale = args[3].lr_scale
        for event in super().train(*args, **options):
            if event.kind == "loss" and self.load is not None:
                event = Event(event.step, "loss", {**event.data, "expert_load": self.load(event.step, scale)})
            yield event


@pytest.fixture
def routed(world):
    """The same world with a mixture-of-experts blueprint and a router guardrail."""
    world.doc["init"]["blueprint"].update(family="moe", moe={"experts": 4, "top_k": 2})
    world.doc["abort"]["min_router_entropy"] = 0.5
    return world


def test_a_mixture_of_experts_model_is_not_trained_without_a_router_guardrail(routed):
    """S6: found before any compute, for every way a recipe can come to train one."""
    del routed.doc["abort"]["min_router_entropy"]
    backend = RoutedBackend(load=lambda step, scale: [1, 1, 1, 1])
    with pytest.raises(PreflightError, match="min_router_entropy") as caught:
        routed(backend)
    assert caught.value.codes == ("missing_router_guardrail",) and backend.seen == []
    routed.doc["stages"][0]["guardrail"] = {"loss_spike_factor": 3.0, "min_router_entropy": 0.5}
    assert routed(backend).status == "promoted", "a stage's own guardrail counts"


def test_a_backend_that_cannot_show_its_router_is_stopped_at_the_first_step(routed):
    """S6: no expert load, no way to see a collapse, so no training."""
    backend = RoutedBackend(load=None)
    with pytest.raises(BackendError, match="expert load") as caught:
        routed(backend)
    assert caught.value.codes == ("no_expert_load",) and backend.saved == []


def test_a_collapsed_router_rolls_the_run_back_while_the_loss_still_looks_fine(routed):
    """S4: one expert taking nearly everything at step 5, on the first attempt only."""
    backend = RoutedBackend(load=lambda step, scale: [97, 1, 1, 1] if step == 5 and scale == 1.0 else [25, 25, 25, 25])
    result = routed(backend)
    entries = read_record(result.record)
    stopped = [entry for entry in entries if entry["kind"] == "guardrail"]
    assert [(entry["step"], entry["reason"], entry["action"]) for entry in stopped] == [(5, "router_collapse", "rollback")]
    assert result.status == "promoted" and result.rollbacks == 1
