"""The LLaMA-Factory backend (SPEC §12.2, B12–B17).

LLaMA-Factory itself is not needed: ``standin_llamafactory.py`` is started in its place,
as a separate program, and behaves as LLaMA-Factory does at the boundary the backend
uses. What is tested is everything on this side of that boundary. That the real
LLaMA-Factory accepts what the backend sends is not tested here.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")

from llmframework.backends import llamafactory  # noqa: E402
from llmframework.backends.base import Batches, tree_sha256  # noqa: E402
from llmframework.backends.llamafactory import (  # noqa: E402
    META_NAME,
    VALUE_HEAD,
    LlamaFactoryBackend,
    conversation,
    default_command,
    error_text,
    prompt,
)
from llmframework.dataloader import DeterministicLoader  # noqa: E402
from llmframework.errors import BackendError, PreflightError, ResumeError, ValidationError  # noqa: E402
from llmframework.ingest import RecordStore, Source, convert  # noqa: E402
from llmframework.manifest import sha256_file  # noqa: E402
from llmframework.recipe import parse_recipe  # noqa: E402
from llmframework.record import read_record  # noqa: E402
from llmframework.run import Dataset, run_recipe, run_stage  # noqa: E402

STANDIN = Path(__file__).with_name("standin_llamafactory.py")
GATE = [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.0}]
ANIMALS = ["cat", "dog", "fox", "owl", "hen", "pig", "bat", "cow"]
CHATS = [[{"role": "user", "content": f"what does the {animal} do on day {day}?"},
          {"role": "assistant", "content": f"the {animal} sleeps on day {day}"}]
         for animal in ANIMALS for day in range(8)]  # fmt: skip
TEXTS = [f"the {animal} sat on mat number {number}" for animal in ANIMALS for number in range(8)]
# A preference: the question, the real answer and a wrong one. Feedback: the question
# with one of the two, marked as wanted or not.
PAIRS = [{"messages": chat[:1], "chosen": chat[1]["content"], "rejected": "the day is unknown"} for chat in CHATS]
FEEDBACK = [{"messages": [pair["messages"][0], {"role": "assistant", "content": pair["chosen" if index % 2 else "rejected"]}],
             "label": bool(index % 2)} for index, pair in enumerate(PAIRS)]  # fmt: skip


def ingest(directory, name, rows):
    raw = directory / f"{name}.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = convert([Source(raw, license="Apache-2.0")], directory / name)
    return report.manifest, directory / name


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(llamafactory, "POLL_SECONDS", 0.02)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A base checkpoint directory, conversations and plain text with held-out parts, and a LoRA recipe."""
    home = tmp_path_factory.mktemp("llamafactory")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    words = [text for chat in CHATS for message in chat for text in [message["content"]]] + TEXTS
    tokenizer.train_from_iterator(words, tokenizers.trainers.WordLevelTrainer(special_tokens=["<unk>"]))
    model = home / "tiny"
    model.mkdir()
    tokenizer.save(str(model / "tokenizer.json"))
    (model / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": tokenizer.get_vocab_size(),
                                                   "max_position_embeddings": 64}), encoding="utf-8")  # fmt: skip
    (model / "weights.json").write_text(json.dumps({"steps": 0}), encoding="utf-8")
    (model / "README.md").write_text("---\nlicense: apache-2.0\n---\n", encoding="utf-8")

    class World:
        root, base = home, model
        chats, chats_root = ingest(home, "chats", [{"messages": chat} for chat in CHATS[:48]])
        chats_eval, chats_eval_root = ingest(home, "chats-eval", [{"messages": chat} for chat in CHATS[48:]])
        texts, texts_root = ingest(home, "texts", [{"text": text} for text in TEXTS[:48]])
        texts_eval, texts_eval_root = ingest(home, "texts-eval", [{"text": text} for text in TEXTS[48:]])
        pairs, pairs_root = ingest(home, "pairs", PAIRS[:48])
        pairs_eval, pairs_eval_root = ingest(home, "pairs-eval", PAIRS[48:])
        feedback, feedback_root = ingest(home, "feedback", FEEDBACK[:48])
        feedback_eval, feedback_eval_root = ingest(home, "feedback-eval", FEEDBACK[48:])

    info = backend_for(World, "describe").describe_checkpoint("local/tiny", "")
    World.recipe = {
        "spec": 1,
        "name": "tiny-chat",
        "init": {"mode": "base", "checkpoint": "local/tiny", "revision": info.revision,
                 "tokenizer_sha256": info.tokenizer_sha256, "seed": 3},  # fmt: skip
        "data": {"manifest": World.chats.id, "licenses": ["Apache-2.0"]},
        "budget": {"max_gpu_hours": 1},
        "abort": {"loss_spike_factor": 3.0, "on_nan": "abort"},
        "stages": [{"name": "sft", "kind": "sft", "method": "lora", "max_seq_len": 32, "exit_gate": GATE,
                    "params": {"batch_size": 4, "max_steps": 12, "checkpoint_every": 4, "learning_rate": 0.02}}],  # fmt: skip
    }
    return World


def backend_for(world, name, **environment):
    """A backend that starts the stand-in, which records what it was asked in ``trace/<name>``."""
    trace = world.root / "trace" / name
    return LlamaFactoryBackend(checkpoints={"local/tiny": world.base}, command=[sys.executable, str(STANDIN)],
                               environment={"STANDIN_TRACE": str(trace), **environment})  # fmt: skip


def launches(world, name):
    file = world.root / "trace" / name / "launches.jsonl"
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def sft(world, name, doc=None, **options):
    backend = options.pop("backend", None) or backend_for(world, name, **options.pop("environment", {}))
    return run_stage(parse_recipe(doc or world.recipe), "sft", backend=backend, manifest=world.chats,
                     data_root=world.chats_root, out_dir=world.root / "runs" / name, eval_manifest=world.chats_eval,
                     eval_root=world.chats_eval_root, **options)  # fmt: skip


def changed(world, **stage):
    doc = copy.deepcopy(world.recipe)
    params = stage.pop("params", {})
    doc["stages"][0].update(stage)
    doc["stages"][0]["params"].update(params)
    return doc


def core_order(world, steps, batch_size=4, seed=3):
    """The records of each step as the core's loader dictates them."""
    loader = DeterministicLoader(world.chats, seed=seed, batch_size=batch_size, policy=parse_recipe(world.recipe).license_policy)
    data = Batches(loader, RecordStore(world.chats, world.chats_root))
    return [[{"messages": record["messages"]} for record in data.records(step)] for step in steps]


def seen_by_engine(segment):
    lines = (segment / "seen.jsonl").read_text(encoding="utf-8").splitlines()
    return {entry["step"]: entry["records"] for entry in map(json.loads, lines)}


@pytest.fixture(scope="module")
def tuned(world):
    """One complete LoRA run, shared by the tests that only read it."""
    return sft(world, "tuned")


# ------------------------------------------------------------------ a complete run

def test_a_stage_trains_on_the_engine_and_is_promoted_by_the_core(world, tuned):
    """§12.2: the engine trains; the gate, the record and the export are the core's."""
    assert (tuned.status, tuned.steps, tuned.rollbacks) == ("promoted", 12, 0)
    assert [step for step, _ in tuned.losses] == list(range(12)), "every step was reported, in order"
    assert tuned.losses[-1][1] < tuned.losses[0][1]
    kinds = [entry["kind"] for entry in read_record(tuned.record)]
    assert kinds == ["start", "checkpoint", "checkpoint", "checkpoint", "gate", "export", "end"]
    gate = next(entry for entry in read_record(tuned.record) if entry["kind"] == "gate")
    assert gate["candidate"]["eval_loss"] < gate["baseline"]["eval_loss"]
    assert tuned.train_tokens > 0


def test_the_engine_is_given_the_stage_as_the_recipe_wrote_it(world, tuned):
    """A2, §12.2: what the engine ran is on disk, and its hash is in the record."""
    start = read_record(tuned.record)[0]
    rendered = world.root / "runs" / "tuned" / "config" / "sft.llamafactory.json"
    assert start["config"] == {rendered.name: sha256_file(rendered)}
    assert start["backend"] == {"name": "llamafactory", "versions": {"llamafactory version": "0.0.0+standin",
                                                                     "Python version": sys.version.split()[0]}}  # fmt: skip
    training = next(launch["config"] for launch in launches(world, "tuned") if launch["config"].get("do_train"))
    assert json.loads(rendered.read_text(encoding="utf-8"))["engine"].items() <= training.items()
    assert (training["stage"], training["finetuning_type"], training["lora_rank"], training["lora_target"]) == ("sft", "lora", 8, "all")
    assert (training["max_steps"], training["per_device_train_batch_size"], training["save_steps"]) == (12, 4, 4)
    assert (training["learning_rate"], training["cutoff_len"], training["seed"]) == (0.02, 32, 3)
    assert training["model_name_or_path"] == str(world.base) and training["logging_steps"] == 1


def test_the_engine_sees_the_records_of_each_step_in_the_cores_order(world, tuned):
    """B13: the engine is told not to shuffle or pack, and is handed the steps in order."""
    training = next(launch["config"] for launch in launches(world, "tuned") if launch["config"].get("do_train"))
    assert training["disable_shuffling"] is True and training["packing"] is False
    seen = seen_by_engine(Path(training["output_dir"]))
    assert [seen[step] for step in range(1, 13)] == core_order(world, range(12))


def test_the_engine_runs_offline_on_one_device(world, tuned):
    """B15: nothing is downloaded, and a checkpoint that is not local is refused."""
    assert all(launch["environment"] == {"HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "0", "USE_HUB_KERNELS": "NO"}
               for launch in launches(world, "tuned"))  # fmt: skip
    with pytest.raises(PreflightError) as caught:
        LlamaFactoryBackend(command=[sys.executable, str(STANDIN)]).describe_checkpoint("someone/model", "a" * 40)
    assert caught.value.codes == ("checkpoint_not_found",)


def test_a_lora_export_is_merged_by_the_engine_and_stands_alone(world, tuned):
    """B9: the next stage, on any backend, needs nothing but the exported directory."""
    merge = next(launch["config"] for launch in launches(world, "tuned") if launch["action"] == "export")
    assert merge["model_name_or_path"] == str(world.base) and merge["adapter_name_or_path"] == str(tuned.checkpoint)
    exported = json.loads((tuned.exported / "weights.json").read_text(encoding="utf-8"))
    assert exported == {"steps": 12, "merged": True}
    assert (tuned.exported / "tokenizer.json").is_file() and not (tuned.exported / META_NAME).exists()
    card = (tuned.exported / "README.md").read_text(encoding="utf-8")
    assert parse_recipe(world.recipe).hash in card and tree_sha256(tuned.checkpoint) in card
    assert not card.startswith("---"), "an export carries no licence unless one is given"


# ------------------------------------------------------------------ the core stays in charge

def test_a_loss_spike_stops_the_engine_and_restarts_it_from_the_last_good_checkpoint(world):
    """B12, B14: checkpoints the engine wrote ahead of the bad step are never reported."""
    result = sft(world, "spiked", environment={"STANDIN_SPIKE": "7@0.02"})
    assert (result.status, result.steps, result.rollbacks) == ("promoted", 12, 1)
    record = read_record(result.record)
    rollback = next(entry for entry in record if entry["kind"] == "rollback")
    assert (rollback["step"], rollback["change"]) == (4, {"lr_scale": 0.5})
    first, second = [launch["config"] for launch in launches(world, "spiked") if launch["config"].get("do_train")]
    assert second["adapter_name_or_path"] == rollback["path"] and second["create_new_adapter"] is False
    assert (second["learning_rate"], second["max_steps"], second["resume_from_checkpoint"]) == (0.01, 8, None)
    assert seen_by_engine(Path(second["output_dir"]))[1] == core_order(world, [4])[0], "step 4 again, not step 0"
    left = sorted(path.name for path in Path(first["output_dir"]).glob("checkpoint-*"))
    assert left == ["checkpoint-4"], "the engine ran on to steps 8 and 12; the core never accepted them"
    assert [step for step, _ in result.losses] == list(range(12))


def test_a_crashed_engine_is_an_error_and_the_run_resumes_inside_the_engines_own_checkpoint(world):
    """B14, B7: after a crash the engine continues from its checkpoint with its optimizer state."""
    with pytest.raises(BackendError, match="simulated crash") as caught:
        sft(world, "crashed", environment={"STANDIN_CRASH": "6"})
    assert caught.value.codes == ("engine_failed",)
    result = sft(world, "crashed", environment={"STANDIN_CRASH": "6"}, resume=True)
    assert (result.status, result.steps, result.rollbacks) == ("promoted", 12, 0)
    first, second = [launch["config"] for launch in launches(world, "crashed") if launch["config"].get("do_train")]
    assert second["resume_from_checkpoint"] == str(Path(first["output_dir"]) / "checkpoint-4")
    assert second["output_dir"] == first["output_dir"] and second["overwrite_output_dir"] is False
    assert second["max_steps"] == 12 and second["learning_rate"] == 0.02
    seen = seen_by_engine(Path(first["output_dir"]))
    assert [seen[step] for step in range(1, 13)] == core_order(world, range(12)), "the data order of an unbroken run"
    uninterrupted = sft(world, "unbroken")
    assert result.losses == uninterrupted.losses[4:], "the steps after the resume are those of an unbroken run"


def test_a_finished_stage_is_not_trained_again(world, tuned):
    """B7"""
    with pytest.raises(ResumeError) as caught:
        sft(world, "tuned", resume=True)
    assert caught.value.codes == ("already_finished",)
    assert sum(1 for launch in launches(world, "tuned") if launch["config"].get("do_train")) == 1


# ------------------------------------------------------------------ refused before any training

@pytest.mark.parametrize(
    "change, code",
    [
        ({"params": {"lora_r": 4}}, "unknown_param"),
        ({"params": {"precision": "int8"}}, "invalid_param"),
        ({"params": {"extra": {"disable_shuffling": False}}}, "invalid_param"),
        ({"params": {"extra": {"output_dir": "elsewhere"}}}, "invalid_param"),
        ({"params": {"extra": ["use_dora"]}}, "invalid_param"),
        ({"position_extension": {"from": 32, "to": 64}}, "unsupported_stage"),
    ],
)
def test_a_stage_the_backend_cannot_run_as_written_is_refused(world, change, code):
    """§12, B15: a setting is never silently dropped, and the core's settings cannot be overridden."""
    doc = changed(world, **change)
    if "position_extension" in change:
        doc["stages"][0]["max_seq_len"] = 64
    with pytest.raises(PreflightError) as caught:
        sft(world, "refused", doc)
    assert code in caught.value.codes
    assert not (world.root / "trace" / "refused").exists(), "the engine was never started to train"


def test_other_llamafactory_settings_pass_through(world):
    """§12.2: the backend does not need to know every option the engine has."""
    sft(world, "extra", changed(world, params={"extra": {"use_dora": True, "loraplus_lr_ratio": 16.0}, "template": "llama3"}))
    training = next(launch["config"] for launch in launches(world, "extra") if launch["config"].get("do_train"))
    assert (training["use_dora"], training["loraplus_lr_ratio"], training["template"]) == (True, 16.0, "llama3")


def test_qlora_asks_the_engine_for_quantized_weights(world):
    """§12.2: a method the reference backend cannot train."""
    result = sft(world, "qlora", changed(world, method="qlora", params={"quantization_bit": 8}))
    training, _, _, merge = [launch["config"] for launch in launches(world, "qlora")]
    assert result.status == "promoted" and (training["finetuning_type"], training["quantization_bit"]) == ("lora", 8)
    assert "quantization_bit" not in merge, "an adapter is merged into the full-precision base"


@pytest.mark.parametrize(
    "messages, usable",
    [
        ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], True),
        ([{"role": "system", "content": "s"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], True),
        ([{"role": "user", "content": "a"}], False),
        ([{"role": "assistant", "content": "b"}, {"role": "user", "content": "a"}], False),
        ([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}], False),
        ([{"role": "user", "content": "a"}, {"role": "tool", "content": "b"}], False),
        ([], False),
    ],
)
def test_only_conversations_the_engine_would_keep_are_accepted(messages, usable):
    """B13: the engine drops a conversation it cannot use, which would shift every later step."""
    assert (conversation({"messages": messages}) is not None) == usable


def test_a_record_the_stage_kind_cannot_use_is_refused_not_skipped(world):
    """B13: text has no answer to learn in a supervised stage."""
    doc = copy.deepcopy(world.recipe)
    doc["data"]["manifest"] = world.texts.id
    backend = backend_for(world, "wrong-records")
    with pytest.raises(PreflightError) as caught:
        run_stage(parse_recipe(doc), "sft", backend=backend, manifest=world.texts, data_root=world.texts_root,
                  out_dir=world.root / "runs" / "wrong-records")  # fmt: skip
    assert caught.value.codes == ("unsupported_record",)
    assert not any(launch["config"].get("do_train") for launch in launches(world, "wrong-records")) if (
        world.root / "trace" / "wrong-records").exists() else True


def test_a_first_stage_from_a_blueprint_is_left_to_another_backend(world):
    """§12.2"""
    doc = copy.deepcopy(world.recipe)
    doc["init"] = {"mode": "scratch", "tokenizer_sha256": doc["init"]["tokenizer_sha256"], "seed": 3,
                   "schedule": {"warmup_steps": 2, "peak_lr": 1.0e-3, "decay": "cosine"},
                   "blueprint": {"family": "dense", "vocab_size": 100, "d_model": 32, "n_layers": 2, "n_heads": 2,
                                 "max_seq_len": 32}}  # fmt: skip
    doc["stages"][0].update(kind="pretrain", method="full")
    backend = LlamaFactoryBackend(tokenizer=world.base, command=[sys.executable, str(STANDIN)])
    with pytest.raises(PreflightError) as caught:
        backend.render(parse_recipe(doc), parse_recipe(doc).stage("sft"), world.root / "nowhere")
    assert caught.value.codes == ("unsupported_stage",)


def test_an_engine_that_cannot_be_started_says_how_to_install_it(world):
    """§12.2"""
    backend = LlamaFactoryBackend(checkpoints={"local/tiny": world.base}, command=["no-such-llamafactory-cli"])
    with pytest.raises(PreflightError, match="pip install llamafactory") as caught:
        sft(world, "missing", backend=backend)
    assert caught.value.codes == ("backend_unavailable",)


def test_the_engine_installed_with_the_project_is_started_with_the_running_python(monkeypatch):
    """§12.2: no PATH is needed to find it; without it, the command is looked up by name."""
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert default_command() == [sys.executable, "-m", "llamafactory.cli"]
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert default_command() == ["llamafactory-cli"]


def test_a_failure_quotes_the_engines_exception_not_whatever_it_printed_last():
    """§12.2: buffered output is written after the traceback that ended the run."""
    output = ("loading\nTraceback (most recent call last):\n  File \"a.py\", line 1, in <module>\n    run()\n"
              "ImportError: bitsandbytes>=0.39.0 is required\nlabel_ids:\n[1, 2, 3]\nlabels:\nthe owl sleeps\n")  # fmt: skip
    quoted = error_text(output)
    assert quoted.startswith("Traceback") and quoted.endswith("ImportError: bitsandbytes>=0.39.0 is required")
    assert error_text("no traceback here\nexit") == "no traceback here\nexit"
    frames = "".join(f'  File "f{n}.py", line {n}, in call\n    step{n}()\n' for n in range(200))
    quoted = error_text("Traceback (most recent call last):\n" + frames + "RuntimeError: no compiler\n", limit=600)
    assert len(quoted) < 700 and "f0.py" in quoted and "f199.py" in quoted and quoted.endswith("RuntimeError: no compiler")


# ------------------------------------------------------------------ preferences and feedback

def other(world, name, kind, data, doc=None, **stage):
    """One stage of another kind, on the dataset that kind trains on."""
    doc = copy.deepcopy(doc or changed(world, kind=kind, **stage))
    train, root = getattr(world, data), getattr(world, f"{data}_root")
    doc["data"]["manifest"] = train.id
    backend = backend_for(world, name)
    return run_stage(parse_recipe(doc), "sft", backend=backend, manifest=train, data_root=root,
                     out_dir=world.root / "runs" / name, eval_manifest=getattr(world, f"{data}_eval"),
                     eval_root=getattr(world, f"{data}_eval_root"))  # fmt: skip


def training(world, name):
    """The configuration of the first training launch of a run."""
    return next(launch["config"] for launch in launches(world, name) if launch["config"].get("do_train"))


def gate_of(result):
    return next(entry for entry in read_record(result.record) if entry["kind"] == "gate")


def test_a_dpo_stage_trains_on_preferences(world):
    """§12.2: the engine is given each prompt with its chosen and its rejected reply."""
    result = other(world, "dpo", "dpo", "pairs", params={"pref_loss": "ipo", "pref_beta": 0.2})
    assert (result.status, result.steps) == ("promoted", 12)
    first = training(world, "dpo")
    assert (first["stage"], first["pref_loss"], first["pref_beta"]) == ("dpo", "ipo", 0.2)
    segment = result.checkpoint.parent
    info = json.loads((segment / "data" / "dataset_info.json").read_text(encoding="utf-8"))["train"]
    assert info["ranking"] is True and info["columns"]["chosen"] == "chosen"
    row = seen_by_engine(segment)[1][0]
    assert row["messages"][-1]["role"] == "user"
    assert row["chosen"] == {"role": "assistant", "content": row["chosen"]["content"]}
    assert row["rejected"]["content"] == "the day is unknown"
    assert result.train_tokens > 0


def test_a_preference_stage_is_evaluated_against_the_model_it_started_from(world):
    """B16: without a reference the engine compares a model with itself, and every model scores the same."""
    result = other(world, "dpo-eval", "dpo", "pairs")
    evaluations = [launch["config"] for launch in launches(world, "dpo-eval") if launch["config"].get("do_eval")]
    assert [config["ref_model"] for config in evaluations] == [str(world.base)] * 2
    gate = gate_of(result)
    assert gate["candidate"]["eval_loss"] < gate["baseline"]["eval_loss"]
    assert (gate["baseline"]["eval_accuracy"], gate["candidate"]["eval_accuracy"]) == (0.0, 1.0)


def test_training_names_the_reference_only_when_the_engine_would_pick_a_checkpoint(world):
    """B16: with an adapter the engine already uses the model without it; fully trained, it must be told."""
    other(world, "dpo-lora-ref", "dpo", "pairs")
    assert "ref_model" not in training(world, "dpo-lora-ref")
    other(world, "dpo-full-ref", "dpo", "pairs", method="full")
    assert training(world, "dpo-full-ref")["ref_model"] == str(world.base)


def test_a_kto_stage_trains_on_feedback(world):
    """§12.2"""
    result = other(world, "kto", "kto", "feedback")
    assert result.status == "promoted"
    first = training(world, "kto")
    assert first["stage"] == "kto" and "pref_loss" not in first and first["pref_beta"] == 0.1
    row = seen_by_engine(result.checkpoint.parent)[1][0]
    assert row["messages"][-1]["role"] == "assistant" and isinstance(row["label"], bool)


@pytest.mark.parametrize("method", ["lora", "full"])
def test_a_reward_model_keeps_its_value_head_when_exported(world, method):
    """B17: the export is a whole model with the value head beside it."""
    result = other(world, f"reward-{method}", "reward_model", "pairs", method=method)
    assert result.status == "promoted"
    assert training(world, f"reward-{method}")["stage"] == "rm"
    assert (result.exported / "value_head.safetensors").is_file() and (result.exported / "config.json").is_file()
    assert "reward model" in (result.exported / "README.md").read_text(encoding="utf-8")
    assert gate_of(result)["candidate"]["eval_accuracy"] > gate_of(result)["baseline"]["eval_accuracy"]


def test_no_stage_can_start_from_a_reward_model(world):
    """B17: a reward model scores replies; it is not a model to go on training."""
    doc = changed(world, kind="reward_model")
    doc["data"]["manifest"] = world.pairs.id
    doc["stages"].append({**copy.deepcopy(doc["stages"][0]), "name": "after", "kind": "dpo"})
    with pytest.raises(ValidationError) as caught:  # found in the recipe itself (C7)
        parse_recipe(doc)
    assert "starts_from_scorer" in caught.value.codes
    scorer = other(world, "scorer", "reward_model", "pairs").exported
    after = changed(world, kind="dpo")
    after["data"]["manifest"] = world.pairs.id
    after["stages"].insert(0, {**copy.deepcopy(after["stages"][0]), "name": "before"})
    with pytest.raises(PreflightError, match="reward model") as caught:  # and by the backend, whatever it is handed
        run_stage(parse_recipe(after), "sft", backend=backend_for(world, "after-reward"), manifest=world.pairs,
                  data_root=world.pairs_root, out_dir=world.root / "runs" / "after-reward", origin=scorer)  # fmt: skip
    assert caught.value.codes == ("unsupported_stage",)


def test_supervised_training_then_preferences_then_a_scorer_in_one_recipe(world):
    """D7, C7: each stage on its own kind of data; the scorer branches off and the recipe goes on."""
    doc = changed(world)
    first = doc["stages"][0]
    doc["stages"] = [
        first,
        {**copy.deepcopy(first), "name": "scorer", "kind": "reward_model", "data": {"manifest": world.pairs.id}},
        {**copy.deepcopy(first), "name": "dpo", "kind": "dpo", "starts_from": "sft", "data": {"manifest": world.pairs.id}},
    ]
    result = run_recipe(
        parse_recipe(doc), backend=backend_for(world, "mixed"), out_dir=world.root / "runs" / "mixed",
        datasets=[Dataset(world.chats, world.chats_root, world.chats_eval, world.chats_eval_root),
                  Dataset(world.pairs, world.pairs_root, world.pairs_eval, world.pairs_eval_root)],
    )  # fmt: skip
    assert result.complete and [stage.stage for stage in result.stages] == ["sft", "scorer", "dpo"]
    sft, scorer, dpo = [launch["config"] for launch in launches(world, "mixed") if launch["config"].get("do_train")]
    assert [config["stage"] for config in (sft, scorer, dpo)] == ["sft", "rm", "dpo"]
    exported = str(result.stages[0].exported)
    assert scorer["model_name_or_path"] == exported and dpo["model_name_or_path"] == exported
    assert (result.stages[1].exported / VALUE_HEAD).is_file() and not (result.checkpoint / VALUE_HEAD).exists()


@pytest.mark.parametrize("kind, data", [("sft", "pairs"), ("dpo", "chats"), ("kto", "pairs"), ("dpo", "feedback"),
                                        ("reward_model", "feedback"), ("pretrain", "pairs")])  # fmt: skip
def test_a_record_of_another_kind_is_refused_not_trained_on(world, kind, data):
    """B13: a preference is not a conversation, and a conversation is not a preference."""
    with pytest.raises(PreflightError) as caught:
        other(world, f"wrong-{kind}-{data}", kind, data, method="full" if kind == "pretrain" else "lora")
    assert caught.value.codes == ("unsupported_record",)


@pytest.mark.parametrize("params, kind", [({"pref_loss": "nonsense"}, "dpo"), ({"pref_beta": 0}, "kto"),
                                          ({"pref_loss": "ipo"}, "kto"), ({"pref_beta": 0.2}, "sft"),
                                          ({"extra": {"ref_model": "elsewhere"}}, "dpo")])  # fmt: skip
def test_preference_settings_are_checked(world, params, kind):
    """B15, B16"""
    data = {"dpo": "pairs", "kto": "feedback", "sft": "chats"}[kind]
    with pytest.raises(PreflightError) as caught:
        other(world, "bad-preference", kind, data, params=params)
    assert caught.value.codes == ("invalid_param",)


def test_a_prompt_ends_with_the_user():
    """B13"""
    user, reply = {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}
    system = {"role": "system", "content": "s"}
    assert prompt({"messages": [user]}) == [user]
    assert prompt({"messages": [system, user, reply, user]}) == [system, user, reply, user]
    for bad in ([user, reply], [reply, user], [user, user], [system], [], [system, reply, user]):
        assert prompt({"messages": bad}) is None, bad


# ------------------------------------------------------------------ stages in sequence

def test_full_training_on_text_then_lora_on_what_it_produced(world):
    """B9: a pretrain stage and a supervised stage, each starting where the last one ended."""
    doc = copy.deepcopy(world.recipe)
    doc["data"]["manifest"] = world.texts.id
    doc["stages"] = [
        {"name": "adapt", "kind": "pretrain", "method": "full", "max_seq_len": 32, "exit_gate": GATE,
         "params": {"batch_size": 4, "max_steps": 6, "checkpoint_every": 4}},
        {"name": "more", "kind": "pretrain", "method": "lora", "max_seq_len": 32, "exit_gate": GATE,
         "params": {"batch_size": 4, "max_steps": 4, "checkpoint_every": 4}},
    ]  # fmt: skip
    result = run_recipe(parse_recipe(doc), backend=backend_for(world, "chain"), manifest=world.texts,
                        data_root=world.texts_root, out_dir=world.root / "runs" / "chain",
                        eval_manifest=world.texts_eval, eval_root=world.texts_eval_root)  # fmt: skip
    assert result.complete and [stage.status for stage in result.stages] == ["promoted", "promoted"]
    first, second = [launch["config"] for launch in launches(world, "chain") if launch["config"].get("do_train")]
    assert (first["stage"], first["finetuning_type"]) == ("pt", "full") and "lora_rank" not in first
    assert second["model_name_or_path"] == str(result.stages[0].exported), "the second stage starts from the first's export"
    assert json.loads((result.checkpoint / "weights.json").read_text(encoding="utf-8")) == {"steps": 10, "merged": True}
    final = result.stages[0].checkpoint
    assert not (result.stages[0].exported / "optimizer.pt").exists() and (final / "optimizer.pt").exists()


def test_folders_given_relative_to_where_the_command_is_typed_work(world, monkeypatch):
    """The engine is started inside the run's folder, so a folder named relative to the
    user's own would be looked for in the wrong place: every folder is made absolute first."""
    monkeypatch.chdir(world.root)
    trace = world.root / "trace" / "relative"
    backend = LlamaFactoryBackend(checkpoints={"local/tiny": Path("tiny")}, command=[sys.executable, str(STANDIN)],
                                  environment={"STANDIN_TRACE": str(trace)})  # fmt: skip
    result = run_stage(parse_recipe(world.recipe), "sft", backend=backend, manifest=world.chats,
                       data_root=Path(world.chats_root.name), out_dir=Path("runs") / "relative",
                       eval_manifest=world.chats_eval, eval_root=Path(world.chats_eval_root.name))  # fmt: skip
    assert result.status == "promoted" and result.checkpoint.is_absolute()
    assert result.exported == world.root / "runs" / "relative" / "export" and (result.exported / "config.json").is_file()
