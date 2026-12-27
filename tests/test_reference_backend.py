"""The reference backend, for real: a tiny model trained on a CPU (SPEC §12.1).

Skipped when PyTorch, transformers, PEFT or tokenizers is not installed. Everything here
is local: a tokenizer trained on the spot, a model with random weights, no downloads.
"""

import copy
import json
import shutil

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

from llmframework.backends.base import Batches, Event, tree_sha256  # noqa: E402
from llmframework.backends.reference import (  # noqa: E402
    META_NAME,
    ReferenceBackend,
    _Encoder,
    describe_directory,
    learning_rate,
)
from llmframework.dataloader import DeterministicLoader  # noqa: E402
from llmframework.errors import ManifestError, PreflightError  # noqa: E402
from llmframework.ingest import RecordStore, Source, convert, read_records  # noqa: E402
from llmframework.manifest import sha256_file  # noqa: E402
from llmframework.recipe import parse_recipe  # noqa: E402
from llmframework.record import read_record  # noqa: E402
from llmframework.run import run_recipe, run_stage  # noqa: E402

ANIMALS = ["cat", "dog", "fox", "owl", "hen", "pig"]
COLOURS = ["red", "blue", "green", "black"]
PLACES = ["mat", "rug", "bed"]
CATS = [f"the {colour} {animal} sat on the {place}" for colour in COLOURS for animal in ANIMALS for place in PLACES]
BIRDS = [f"a {colour} {animal} flew over the {place} at night" for colour in COLOURS for animal in ANIMALS for place in PLACES]
GATE = [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.0}]


def ingest(directory, name, texts):
    raw = directory / f"{name}.jsonl"
    raw.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
    report = convert([Source(raw, license="Apache-2.0")], directory / name)
    return report.manifest, directory / name


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A tokenizer, two small corpora with held-out parts, and a scratch recipe for a 2-layer model."""
    home = tmp_path_factory.mktemp("reference")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=120, special_tokens=["<unk>", "<s>", "</s>"])
    tokenizer.train_from_iterator(CATS + BIRDS + ["user: assistant: hello"], trainer)
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)]
    )
    (home / "tokenizer").mkdir()
    tokenizer.save(str(home / "tokenizer" / "tokenizer.json"))

    class World:
        root = home
        tokenizer_file = home / "tokenizer" / "tokenizer.json"
        vocab = tokenizer.get_vocab_size()
        cats, cats_root = ingest(home, "cats", CATS[:64])
        cats_eval, cats_eval_root = ingest(home, "cats-eval", CATS[64:])
        birds, birds_root = ingest(home, "birds", BIRDS[:64])
        birds_eval, birds_eval_root = ingest(home, "birds-eval", BIRDS[64:])

    World.scratch = {
        "spec": 1,
        "name": "tiny-from-scratch",
        "init": {
            "mode": "scratch",
            "blueprint": {"family": "dense", "vocab_size": World.vocab, "d_model": 32, "n_layers": 2,
                          "n_heads": 2, "max_seq_len": 32},  # fmt: skip
            "tokenizer_sha256": sha256_file(World.tokenizer_file),
            "seed": 7,
            "schedule": {"warmup_steps": 2, "peak_lr": 1.0e-2, "decay": "cosine"},
        },
        "data": {"manifest": World.cats.id, "licenses": ["Apache-2.0"]},
        "budget": {"max_gpu_hours": 1, "max_train_tokens": 1.0e6},
        "abort": {"loss_spike_factor": 3.0, "on_nan": "abort"},
        "stages": [{"name": "pretrain", "kind": "pretrain", "method": "full", "max_seq_len": 32, "exit_gate": GATE,
                    "params": {"batch_size": 8, "max_steps": 24, "checkpoint_every": 8}}],  # fmt: skip
    }
    return World


def scratch_run(world, out, doc=None, backend=None, **options):
    backend = backend or ReferenceBackend(tokenizer=world.tokenizer_file, device="cpu")
    options.setdefault("eval_manifest", world.cats_eval)
    options.setdefault("eval_root", world.cats_eval_root)
    return run_stage(parse_recipe(doc or world.scratch), "pretrain", backend=backend, manifest=world.cats,
                     data_root=world.cats_root, out_dir=world.root / out, **options)  # fmt: skip


@pytest.fixture(scope="module")
def pretrained(world):
    """One complete from-scratch run, shared by the tests that only read it."""
    return scratch_run(world, "pretrained")


@pytest.fixture(scope="module")
def base(world, pretrained):
    """The pretrained model exported as a checkpoint others can build on, and a LoRA recipe for it."""
    backend = ReferenceBackend(device="cpu")
    directory = world.root / "exported" / "tiny-cats"
    info = backend.export(pretrained.checkpoint, directory, license="apache-2.0")
    doc = {
        "spec": 1,
        "name": "tiny-birds-lora",
        "init": {"mode": "base", "checkpoint": "local/tiny-cats", "revision": info.revision,
                 "tokenizer_sha256": info.tokenizer_sha256, "seed": 3},  # fmt: skip
        "data": {"manifest": world.birds.id, "licenses": ["Apache-2.0"]},
        "budget": {"max_gpu_hours": 1},
        "abort": {"loss_spike_factor": 3.0, "on_nan": "abort"},
        "stages": [{"name": "sft", "kind": "sft", "method": "lora", "max_seq_len": 32, "exit_gate": GATE,
                    "params": {"batch_size": 8, "max_steps": 16, "checkpoint_every": 8, "learning_rate": 2.0e-2,
                               "lora_rank": 4, "lora_alpha": 8, "lora_targets": ["q_proj", "v_proj", "up_proj"]}}],  # fmt: skip
    }

    class Base:
        path, described, recipe = directory, info, doc

    return Base


def lora_run(world, base, out, doc=None, **options):
    backend = options.pop("backend", None) or ReferenceBackend(checkpoints={"local/tiny-cats": base.path}, device="cpu")
    return run_stage(parse_recipe(doc or base.recipe), "sft", backend=backend, manifest=world.birds,
                     data_root=world.birds_root, out_dir=world.root / out, eval_manifest=world.birds_eval,
                     eval_root=world.birds_eval_root, **options)  # fmt: skip


def codes(run, *args, **options):
    with pytest.raises(PreflightError) as caught:
        run(*args, **options)
    return set(caught.value.codes)


# ------------------------------------------------------------------ from scratch

def test_a_model_trained_from_scratch_learns_and_is_promoted(world, pretrained):
    losses = [loss for _, loss in pretrained.losses]
    assert pretrained.status == "promoted" and pretrained.steps == 24 and pretrained.rollbacks == 0
    assert losses[-1] < 0.7 * losses[0], "the loss fell"
    gate = next(entry for entry in read_record(pretrained.record) if entry["kind"] == "gate")
    assert gate["candidate"]["eval_loss"] < gate["baseline"]["eval_loss"], "better than its random starting point"
    assert gate["checkpoint"] == tree_sha256(pretrained.checkpoint)
    assert pretrained.train_tokens > 24 * 8 * 5


def test_the_record_and_rendered_config_say_exactly_what_ran(world, pretrained):
    """A2, §12: the configuration the engine ran is on disk, and its hash is in the record."""
    start = read_record(pretrained.record)[0]
    rendered = world.root / "pretrained" / "config" / "pretrain.reference.json"
    config = json.loads(rendered.read_text(encoding="utf-8"))
    assert start["config"] == {"pretrain.reference.json": sha256_file(rendered)}
    assert start["backend"]["name"] == "reference" and {"torch", "transformers", "peft"} <= set(start["backend"]["versions"])
    assert start["tokenizer"] == {"sha256": sha256_file(world.tokenizer_file), "vocab_size": world.vocab}
    assert config["model"]["config"]["hidden_size"] == 32 and config["model"]["config"]["num_hidden_layers"] == 2
    assert (config["method"], config["learning_rate"], config["warmup_steps"], config["decay"]) == ("full", 1.0e-2, 2, "cosine")
    assert config["chat_format"] == "plain" and config["seed"] == 7
    assert config["hub_kernels"] is False


def test_the_same_recipe_gives_the_same_run(world, pretrained):
    """P10, D1: seed, data order and initial weights are all part of the recipe."""
    again = scratch_run(world, "again")
    assert [loss for _, loss in again.losses] == pytest.approx([loss for _, loss in pretrained.losses], rel=1e-5)


def test_a_crashed_run_resumes_to_the_same_result(world, pretrained):
    """B7, D2: weights, optimizer and data position all come back from the checkpoint."""

    class Crashing(ReferenceBackend):
        def train(self, *args, **options):
            for event in super().train(*args, **options):
                if event.kind == "loss" and event.step == 13:
                    raise KeyboardInterrupt
                yield event

    with pytest.raises(KeyboardInterrupt):
        scratch_run(world, "crashed", backend=Crashing(tokenizer=world.tokenizer_file, device="cpu"))
    resumed = scratch_run(world, "crashed", resume=True)
    assert resumed.status == "promoted" and resumed.losses[0][0] == 8
    expected = [loss for step, loss in pretrained.losses if step >= 8]
    assert [loss for _, loss in resumed.losses] == pytest.approx(expected, rel=1e-4)

    def final_loss(result):
        return next(e for e in read_record(result.record) if e["kind"] == "gate")["candidate"]["eval_loss"]

    assert final_loss(resumed) == pytest.approx(final_loss(pretrained), rel=1e-4)


def test_a_rollback_restores_the_checkpoint_and_lowers_the_learning_rate(world, pretrained):
    """B4 with real weights. The loss reported for step 12 is faked to be huge, once; the
    run goes back to the checkpoint at step 8 and carries on at half the learning rate."""

    class Spiking(ReferenceBackend):
        def train(self, recipe, stage, data, start, **options):
            for event in super().train(recipe, stage, data, start, **options):
                if event.kind == "loss" and event.step == 12 and start.lr_scale == 1.0:
                    event = Event(event.step, "loss", {**event.data, "loss": 1.0e6})
                yield event

    result = scratch_run(world, "spiked", backend=Spiking(tokenizer=world.tokenizer_file, device="cpu"))
    rollback = next(entry for entry in read_record(result.record) if entry["kind"] == "rollback")
    assert (result.status, result.rollbacks, result.steps) == ("promoted", 1, 24)
    assert (rollback["step"], rollback["change"]) == (8, {"lr_scale": 0.5})
    assert result.checkpoint.name == "step-00000024-lr0.5", "checkpoints written after a rollback overwrite nothing"

    clean, spiked = dict(pretrained.losses), dict(result.losses)
    # Step 8 is computed with the restored weights on the same batch, before any update at the new rate.
    assert [spiked[step] for step in range(9)] == pytest.approx([clean[step] for step in range(9)], rel=1e-5)
    assert spiked[10] != pytest.approx(clean[10], rel=1e-5), "from there on the learning rate differs"


# ------------------------------------------------------------------ what it refuses

def test_the_tokenizer_in_use_must_be_the_one_the_recipe_pins(world, tmp_path):
    """P3, P11"""
    other = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>": 0, "the": 1}, unk_token="<unk>"))
    other.save(str(tmp_path / "tokenizer.json"))
    backend = ReferenceBackend(tokenizer=tmp_path, device="cpu")
    assert codes(scratch_run, world, "wrong-tokenizer", backend=backend) == {"tokenizer_mismatch", "vocab_mismatch"}
    assert codes(scratch_run, world, "no-tokenizer", backend=ReferenceBackend(device="cpu")) == {"tokenizer_not_found"}


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda doc: doc["stages"][0].update(method="lora"), {"unsupported_stage"}),
        (lambda doc: doc["stages"][0].update(method="qlora"), {"backend_cannot:qlora"}),
        (lambda doc: doc["stages"][0].update(kind="agentic_rl"), {"backend_cannot:agentic_rl"}),
        (lambda doc: doc["init"]["blueprint"].update(family="moe", moe={"experts": 4, "top_k": 2}), {"missing_router_guardrail"}),
        (lambda doc: doc["init"].update(transforms=[]) or doc["stages"][0].update(kind="dpo"), {"backend_cannot:dpo"}),
        (lambda doc: doc["stages"][0]["params"].update(learning_rte=0.1), {"unknown_param"}),
        (lambda doc: doc["stages"][0]["params"].update(learning_rate=-1), {"invalid_param"}),
        (lambda doc: doc["init"]["blueprint"].update(params={"activation": "relu"}), {"unknown_param"}),
        (lambda doc: doc["init"]["blueprint"].update(n_heads=5), {"invalid_param"}),
    ],
)
def test_a_stage_the_backend_cannot_run_as_written_is_refused_before_training(world, change, expected):
    """B1: a setting the engine would ignore is an error, not a surprise."""
    doc = copy.deepcopy(world.scratch)
    change(doc)
    assert codes(scratch_run, world, "refused", doc=doc) == expected
    assert not (world.root / "refused" / "checkpoints").exists()


# ------------------------------------------------------------------ building on a checkpoint

def test_an_exported_checkpoint_describes_itself(world, pretrained, base):
    """P2, P5: a local checkpoint's revision is its content hash."""
    info = base.described
    assert info.revision == tree_sha256(base.path)[:40]
    assert (info.tokenizer_sha256, info.vocab_size) == (sha256_file(world.tokenizer_file), world.vocab)
    assert (info.family, info.max_positions, info.license) == ("dense", 32, "Apache-2.0")
    assert not (base.path / "optimizer.pt").exists() and not (base.path / META_NAME).exists()
    assert parse_recipe(world.scratch).hash in (base.path / "README.md").read_text(encoding="utf-8")


def test_lora_on_a_base_checkpoint_learns_new_data_without_touching_the_base(world, base):
    before = tree_sha256(base.path)
    result = lora_run(world, base, "lora")
    gate = next(entry for entry in read_record(result.record) if entry["kind"] == "gate")
    assert result.status == "promoted"
    assert gate["candidate"]["eval_loss"] < 0.9 * gate["baseline"]["eval_loss"]
    assert tree_sha256(base.path) == before
    files = {file.name for file in result.checkpoint.iterdir()}
    assert "adapter_model.safetensors" in files and "model.safetensors" not in files
    start = read_record(result.record)[0]
    assert start["checkpoint"]["revision"] == base.described.revision and start["checkpoint"]["license"] == "Apache-2.0"

    # Exporting merges the adapter: the result stands alone and scores what the adapter scored.
    backend = ReferenceBackend(device="cpu")
    merged = backend.export(result.checkpoint, world.root / "exported" / "tiny-birds", license="Apache-2.0")
    assert merged.architecture_sha256 == base.described.architecture_sha256
    assert sha256_file(world.root / "exported/tiny-birds/model.safetensors") != sha256_file(base.path / "model.safetensors")
    doc = copy.deepcopy(base.recipe)
    doc["init"].update(checkpoint="local/tiny-birds", revision=merged.revision)
    standalone = ReferenceBackend(checkpoints={"local/tiny-birds": world.root / "exported" / "tiny-birds"}, device="cpu")
    recipe = parse_recipe(doc)
    held_out = list(read_records(world.birds_eval, world.birds_eval_root))
    score = standalone.evaluate(recipe, recipe.stage("sft"), None, held_out)["eval_loss"]
    assert score == pytest.approx(gate["candidate"]["eval_loss"], rel=1e-4)


def test_a_base_checkpoint_that_changed_since_it_was_pinned_is_refused(world, base, tmp_path):
    """P5: one edited file is a different revision."""
    copied = tmp_path / "tiny-cats"
    shutil.copytree(base.path, copied)
    config = json.loads((copied / "config.json").read_text(encoding="utf-8"))
    config["attention_dropout"] = 0.5
    (copied / "config.json").write_text(json.dumps(config), encoding="utf-8")
    backend = ReferenceBackend(checkpoints={"local/tiny-cats": copied}, device="cpu")
    assert codes(lora_run, world, base, "edited-base", backend=backend) == {"revision_mismatch"}
    assert describe_directory(copied, "x").architecture_sha256 != base.described.architecture_sha256


def test_a_checkpoint_with_no_declared_licence_is_not_allowed(world, base, pretrained, tmp_path):
    """P7: an output carries no licence unless its maker gives one, and none is not on any allow-list."""
    backend = ReferenceBackend(device="cpu")
    info = backend.export(pretrained.checkpoint, tmp_path / "unlicensed")
    assert info.license == "UNKNOWN"
    doc = copy.deepcopy(base.recipe)
    doc["init"]["revision"] = info.revision
    backend = ReferenceBackend(checkpoints={"local/tiny-cats": tmp_path / "unlicensed"}, device="cpu")
    assert codes(lora_run, world, base, "unlicensed-base", doc=doc, backend=backend) == {"license_not_allowed"}
    with pytest.raises(ManifestError):
        ReferenceBackend(device="cpu").export(pretrained.checkpoint, tmp_path / "bad", license="free for all")


def test_a_licence_the_hub_lists_as_other_is_read_by_its_name_and_hidden_folders_are_not_the_model(base, tmp_path):
    """M7, P5: `license: other` with `license_name: x` is LicenseRef-x; a download tool's notes do not change the revision."""
    copied = tmp_path / "tiny-cats"
    shutil.copytree(base.path, copied)
    (copied / "README.md").write_text("---\nlicense: other\nlicense_name: some_research licence\n---\n", encoding="utf-8")
    info = describe_directory(copied, "x")
    assert info.license == "LicenseRef-some-research"
    (copied / "README.md").write_text("---\nlicense: other\n---\n", encoding="utf-8")
    assert describe_directory(copied, "x").license == "other", "no name: not a licence any allow-list can hold"
    before = describe_directory(copied, "x").revision
    (copied / ".cache" / "notes").mkdir(parents=True)
    (copied / ".cache" / "notes" / "fetched").write_text("now", encoding="utf-8")
    assert describe_directory(copied, "x").revision == before
    (copied / ".gitattributes").write_text("* text", encoding="utf-8")
    assert describe_directory(copied, "x").revision != before, "a file of the model's own folder still counts"


def test_nothing_is_downloaded_unless_asked_for(world, base, monkeypatch, tmp_path):
    """A checkpoint that is not local is an error by default; with hub=True the pinned commit is fetched."""
    assert codes(lora_run, world, base, "offline", backend=ReferenceBackend(device="cpu")) == {"checkpoint_not_found"}

    import huggingface_hub

    commit = "c" * 40
    snapshot = tmp_path / "models--local--tiny-cats" / "snapshots" / commit
    shutil.copytree(base.path, snapshot)
    asked = []

    def fake_download(repo_id, revision):
        asked.append((repo_id, revision))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    info = ReferenceBackend(hub=True, device="cpu").describe_checkpoint("local/tiny-cats", commit)
    assert asked == [("local/tiny-cats", commit)]
    assert (info.revision, info.license, info.tokenizer_sha256) == (commit, "Apache-2.0", base.described.tokenizer_sha256)


# ------------------------------------------------------------------ several stages

def test_a_two_stage_recipe_pretrains_then_tunes_what_it_pretrained(world):
    """B9 with real weights: LoRA in stage two is applied to the model stage one produced."""
    doc = copy.deepcopy(world.scratch)
    doc["stages"].append(
        {"name": "sft", "kind": "sft", "method": "lora", "max_seq_len": 32,
         "exit_gate": [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.05}],
         "params": {"batch_size": 8, "max_steps": 8, "checkpoint_every": 4, "learning_rate": 5.0e-3,
                    "lora_rank": 4, "lora_alpha": 8}}  # fmt: skip
    )
    result = run_recipe(
        parse_recipe(doc), backend=ReferenceBackend(tokenizer=world.tokenizer_file, device="cpu"),
        manifest=world.cats, data_root=world.cats_root, eval_manifest=world.cats_eval,
        eval_root=world.cats_eval_root, out_dir=world.root / "two-stage",
    )  # fmt: skip
    assert result.complete and [stage.status for stage in result.stages] == ["promoted", "promoted"]

    def gate(stage):
        return next(entry for entry in read_record(stage.record) if entry["kind"] == "gate")

    first, second = result.stages
    # Stage two's starting score is stage one's final score: same weights, same held-out set.
    assert gate(second)["baseline"]["eval_loss"] == pytest.approx(gate(first)["candidate"]["eval_loss"], rel=1e-4)
    assert read_record(second.record)[0]["origin"] == tree_sha256(first.exported)

    adapter = {file.name for file in second.checkpoint.iterdir()}
    final = {file.name for file in result.checkpoint.iterdir()}
    assert "adapter_model.safetensors" in adapter and "model.safetensors" not in adapter
    assert {"model.safetensors", "config.json", "tokenizer.json"} <= final and "adapter_model.safetensors" not in final
    assert sha256_file(result.checkpoint / "model.safetensors") != sha256_file(first.exported / "model.safetensors")
    rendered = json.loads((world.root / "two-stage/02-sft/config/sft.reference.json").read_text(encoding="utf-8"))
    assert rendered["model"] == {"source": "previous_stage", "sha256": tree_sha256(first.exported)}


# ------------------------------------------------------------------ smaller pieces

def test_a_probe_measures_real_steps_and_keeps_nothing(world, tmp_path):
    """§4.3"""
    recipe = parse_recipe(world.scratch)
    loader = DeterministicLoader(world.cats, seed=7, batch_size=8, policy=recipe.license_policy)
    backend = ReferenceBackend(tokenizer=world.tokenizer_file, device="cpu")
    probe = backend.probe(recipe, recipe.stage("pretrain"), Batches(loader, RecordStore(world.cats, world.cats_root)), 3)
    assert probe.steps == 3 and probe.tokens_per_second > 0
    assert probe.peak_vram_gib is None, "a CPU cannot report device memory"


def test_conversations_use_the_tokenizers_chat_template_when_it_has_one(world, tmp_path):
    """The format a chat model was trained with is the only right one; without a template, plain lines."""
    record = {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hello"}]}
    plain = _Encoder(world.tokenizer_file)
    assert plain.chat_format == "plain"
    assert plain.ids(record) == plain.ids({"text": "user: hello\nassistant: hello\n"})

    shutil.copyfile(world.tokenizer_file, tmp_path / "tokenizer.json")
    template = "{% for m in messages %}<s> {{ m['role'] }} : {{ m['content'] }} </s>{% endfor %}"
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "chat_template": template}), encoding="utf-8"
    )
    templated = _Encoder(tmp_path / "tokenizer.json")
    assert templated.chat_format == "template"
    ids = templated.ids(record)
    assert ids.count(1) == 2 and ids.count(2) == 2, "one <s> … </s> pair per message, none added on top"
    assert ids != plain.ids(record)


def test_a_loaded_model_runs_only_the_code_that_is_installed(base):
    """B11: transformers would otherwise fetch compiled kernels from the Hub on a GPU."""
    import os

    import transformers

    from llmframework.backends import reference

    assert os.environ["USE_HUB_KERNELS"] == "NO"
    assert reference._load(transformers, base.path).use_kernels is False


def test_a_gpu_that_cannot_be_used_stops_the_run_with_the_reason(world, monkeypatch):
    """B10: asked for by name, an unusable device is an error; `auto` falls back to the CPU."""
    import torch

    from llmframework.backends import reference

    monkeypatch.setattr(reference, "device_problem", lambda torch, device: "this card is too old for this build")
    backend = ReferenceBackend(tokenizer=world.tokenizer_file, device="cuda")
    with pytest.raises(PreflightError, match="too old") as caught:
        scratch_run(world, "unusable-gpu", backend=backend)
    assert set(caught.value.codes) == {"device_unusable"}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert ReferenceBackend(tokenizer=world.tokenizer_file)._torch_device(torch).type == "cpu"


def test_the_learning_rate_is_a_pure_function_of_the_step():
    rate = lambda step, **options: learning_rate(step, 100, peak=1.0, warmup=10, decay="cosine", **options)  # noqa: E731
    assert rate(0) == pytest.approx(0.1) and rate(9) == pytest.approx(1.0) and rate(10) == pytest.approx(1.0)
    assert rate(55) == pytest.approx(0.5) and rate(100) == pytest.approx(0.0, abs=1e-12)
    assert rate(55, scale=0.5) == pytest.approx(0.25)
    assert learning_rate(50, 100, peak=2.0, warmup=0, decay="linear") == pytest.approx(1.0)
    assert learning_rate(99, 100, peak=2.0, warmup=0, decay="constant") == 2.0


# ------------------------------------------------------------------ from the command line

def test_the_train_command_runs_a_recipe_from_files(world, capsys):
    """The same run as above, started the way the README says: a recipe file and folders written by convert."""
    from llmframework.cli import main

    recipe = world.root / "recipe-for-command.json"
    recipe.write_text(json.dumps(world.scratch), encoding="utf-8")
    arguments = ["train", str(recipe), "--data", str(world.cats_root), "--tokenizer", str(world.tokenizer_file), "--device", "cpu"]
    out = world.root / "from-command"
    assert main(arguments + ["--eval", str(world.cats_eval_root), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "pretrain: pretrain, full, on the reference backend, starting from the recipe's blueprint" in printed
    assert "pretrain: promoted after 24 steps" in printed and "eval_loss:" in printed
    assert f"Done. The model is in {out / '01-pretrain' / 'export'}" in printed and (out / "01-pretrain" / "export" / "config.json").is_file()

    assert main(arguments + ["--eval", str(world.cats_eval_root), "--out", str(out)]) == 2, "a run is never written over"
    refusal = capsys.readouterr().err
    assert "run_exists" in refusal and "add --resume" in refusal

    assert main(arguments + ["--out", str(world.root / "from-command-unjudged")]) == 1, "trained, but not promoted"
    printed = capsys.readouterr().out
    assert "nothing can be promoted without a held-out set" in printed and "did not finish" in printed
