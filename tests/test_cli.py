"""The command line (``llmframework.cli``): convert raw files, describe what a recipe pins."""

import json
import sys
from pathlib import Path

import pytest

from llmframework.cli import choose_backend, main, precision_problem
from llmframework.recipe import parse_recipe
from llmframework.manifest import load_manifest, verify_manifest


@pytest.fixture
def raw(tmp_path):
    """A folder of raw files as a user might have them: two pages, some JSON lines, one file that is not text."""
    folder = tmp_path / "raw"
    (folder / "wiki").mkdir(parents=True)
    (folder / "wiki" / "a.txt").write_text("First page.\n", encoding="utf-8")
    (folder / "wiki" / "b.md").write_text("# Second\n\npage\n", encoding="utf-8")
    (folder / "notes.jsonl").write_text('{"body": "one"}\n{"body": "two"}\n{"other": 1}\n', encoding="utf-8")
    (folder / "thing.bin").write_bytes(b"\x00\x01")
    return folder


def run(*arguments):
    return main([str(argument) for argument in arguments])


def test_convert_writes_shards_and_a_manifest_to_the_folder_named(raw, tmp_path, capsys):
    """I1, I8: the raw files stay where they are; --out receives everything, and the manifest verifies."""
    out = tmp_path / "data"
    before = sorted(path.name for path in raw.rglob("*"))
    assert run("convert", raw, "--license", "CC-BY-4.0", "--map", "text=body", "--out", out) == 0
    printed = capsys.readouterr().out
    manifest = load_manifest(out / "manifest.json")
    verify_manifest(manifest, out)
    assert manifest.id in printed and "data.manifest" in printed
    assert "Converted 3 of 4 files into 4 records." in printed
    assert "1 missing_field" in printed or "1 missing_mapping" in printed
    assert "1 unsupported_format" in printed and "thing.bin" in printed
    assert sorted(path.name for path in raw.rglob("*")) == before, "the raw folder is not touched"


def test_convert_reports_as_json_when_asked(raw, tmp_path, capsys):
    assert run("convert", raw / "wiki", "--license", "MIT", "--out", tmp_path / "data", "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_id"] == load_manifest(tmp_path / "data" / "manifest.json").id
    assert (report["files"], report["records"], report["rejections"]) == (2, 2, [])
    assert [shard["license"] for shard in report["shards"]] == ["MIT"]


def test_sources_with_different_licences_and_layouts_come_from_a_file(raw, tmp_path, capsys):
    """Paths in the file are relative to the file, so a corpus can carry its own list."""
    (raw / "chats.json").write_text(json.dumps([{"conversations": [
        {"from": "human", "value": "hello"}, {"from": "gpt", "value": "hi"}]}]), encoding="utf-8")  # fmt: skip
    (raw / "sources.json").write_text(json.dumps([
        {"path": "wiki", "license": "CC-BY-SA-4.0"},
        {"path": "chats.json", "license": "MIT", "format": "sharegpt"},
        {"path": "notes.jsonl", "license": "Apache-2.0", "mapping": {"text": "body"}},
    ]), encoding="utf-8")  # fmt: skip
    assert run("convert", "--sources", raw / "sources.json", "--out", tmp_path / "data", "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert sorted(shard["license"] for shard in report["shards"]) == ["Apache-2.0", "CC-BY-SA-4.0", "MIT"]
    assert report["records"] == 5


def test_files_given_no_licence_are_converted_but_quarantined_and_the_output_says_so(raw, tmp_path, capsys):
    """I6"""
    assert run("convert", raw / "wiki", "--out", tmp_path / "data") == 0
    printed = capsys.readouterr().out
    assert "QUARANTINED (unknown_license)" in printed and "--license" in printed


@pytest.mark.parametrize(
    "arguments, said",
    [
        (["{raw}/nowhere", "--license", "MIT"], "no such file or folder"),
        (["{raw}/wiki", "--license", "Apache 2"], "invalid_license"),
        (["{raw}/wiki", "--license", "MIT", "--map", "body"], "NAME=FIELD"),
        (["--license", "MIT"], "nothing to convert"),
        (["--sources", "{raw}/notes.jsonl"], "sources file"),
        (["--sources", "{raw}/notes.jsonl", "--license", "MIT"], "each source carries its own"),
    ],
)
def test_a_conversion_that_cannot_be_done_says_why_and_writes_nothing(raw, tmp_path, capsys, arguments, said):
    out = tmp_path / "data"
    assert run("convert", *[argument.replace("{raw}", str(raw)) for argument in arguments], "--out", out) == 2
    assert said in capsys.readouterr().err and not (out / "manifest.json").exists()


def test_convert_never_writes_over_an_earlier_conversion(raw, tmp_path, capsys):
    out = tmp_path / "data"
    assert run("convert", raw / "wiki", "--license", "MIT", "--out", out) == 0
    first = (out / "manifest.json").read_bytes()
    assert run("convert", raw / "wiki", "--license", "MIT", "--out", out) == 2
    assert "output_not_empty" in capsys.readouterr().err and (out / "manifest.json").read_bytes() == first


def test_a_run_that_converts_nothing_is_not_a_success(raw, tmp_path, capsys):
    assert run("convert", raw / "thing.bin", "--license", "MIT", "--out", tmp_path / "data") == 1
    assert "Nothing was written that can be trained on" in capsys.readouterr().out


def test_describe_prints_what_a_recipe_pins(tmp_path, capsys):
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(["the cat sat on the mat"], tokenizers.trainers.BpeTrainer(vocab_size=40, special_tokens=["<unk>"]))
    folder = tmp_path / "model"
    folder.mkdir()
    tokenizer.save(str(folder / "tokenizer.json"))
    assert run("describe", folder / "tokenizer.json") == 0
    printed = capsys.readouterr().out
    assert "mode: scratch" in printed and f"vocab_size: {tokenizer.get_vocab_size()}" in printed

    (folder / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": tokenizer.get_vocab_size(),
                                                    "max_position_embeddings": 64}), encoding="utf-8")  # fmt: skip
    assert run("describe", folder, "--name", "my-org/base-model") == 0
    printed = capsys.readouterr().out
    assert "mode: base" in printed and "checkpoint: my-org/base-model" in printed and "revision: " in printed
    assert run("describe", tmp_path / "nowhere") == 2


# ------------------------------------------------------------------ train

CAPABILITIES = {
    "reference": frozenset({"base", "scratch", "dense", "moe", "matmulfree", "moe_upcycle", "ternary_experts", "full", "lora",
                            "pretrain", "sft"}),
    "llamafactory": frozenset({"base", "scratch", "dense", "full", "lora", "qlora", "pretrain", "sft", "dpo", "kto",
                               "reward_model"}),
}  # fmt: skip


def test_a_library_that_is_not_installed_is_named_with_what_to_do(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "tokenizers", None)  # as if it had never been installed
    assert run("describe", folder / "tokenizer.json") == 2
    said = capsys.readouterr().err
    assert "needs the Python package 'tokenizers'" in said and "python install.py" in said and "docker run" in said
    assert "Traceback" not in said and "[backend_unavailable]" in said


def test_the_capabilities_this_test_assumes_are_the_backends_own():
    from llmframework.backends.llamafactory import LlamaFactoryBackend
    from llmframework.backends.reference import ReferenceBackend

    assert ReferenceBackend().capabilities() == CAPABILITIES["reference"]
    assert LlamaFactoryBackend().capabilities() == CAPABILITIES["llamafactory"]


def test_each_stage_goes_to_the_backend_that_can_run_it(base_doc, scratch_doc):
    """LLaMA-Factory where it can; the reference backend for a blueprint and for mixture-of-experts models."""
    gate = base_doc["stages"][0]["exit_gate"]

    def stage(name, kind="sft", method="lora", **more):
        return {"name": name, "kind": kind, "method": method, "max_seq_len": 4096, "exit_gate": gate, **more}

    def chosen(doc, family=None, gpu=True):
        recipe = parse_recipe(doc)
        return [choose_backend(recipe, each["name"], family, CAPABILITIES, gpu) for each in recipe.stages]

    base_doc["stages"] = [stage("sft"), stage("q", method="qlora"), stage("dpo", "dpo"), stage("full", method="full")]
    assert chosen(base_doc, "dense") == ["llamafactory"] * 4
    assert chosen(base_doc, "dense", gpu=False) == ["reference", "llamafactory", "llamafactory", "reference"], \
        "with no GPU the run is a small one: the reference backend where it can"
    recipe = parse_recipe(base_doc)
    on = dict(zip(["sft", "q", "dpo", "full"], chosen(base_doc, "dense", gpu=False)))
    assert precision_problem(recipe, on, gpu=True) is None
    assert "stage q" in precision_problem(recipe, on, gpu=False) and "precision: fp32" in precision_problem(recipe, on, gpu=False)
    for each in base_doc["stages"]:
        each["params"] = {"precision": "fp32"}
    assert precision_problem(parse_recipe(base_doc), on, gpu=False) is None
    assert chosen(base_doc, "moe") == ["reference", "llamafactory", "llamafactory", "reference"], \
        "what neither can run is left to the first, whose refusal says why"

    scratch_doc["stages"] = [stage("pretrain", "pretrain", "full"), stage("sft"), stage("again", "pretrain", "full", starts_from="init")]
    assert chosen(scratch_doc) == ["reference", "llamafactory", "reference"]
    assert chosen(scratch_doc, gpu=False) == ["reference", "reference", "reference"]
    scratch_doc["init"]["blueprint"].update(family="moe", moe={"experts": 4, "top_k": 2})
    scratch_doc["abort"]["min_router_entropy"] = 0.5
    assert chosen(scratch_doc) == ["reference", "reference", "reference"]

    base_doc["stages"] = [stage("convert", method="full"), stage("tune")]
    base_doc["init"]["transforms"] = [{"kind": "moe_upcycle", "experts": 4, "top_k": 2, "acknowledge": "architecture-change"}]
    base_doc["abort"]["min_router_entropy"] = 0.5
    assert chosen(base_doc, "dense") == ["reference", "reference"]


@pytest.mark.parametrize(
    "arguments, said",
    [
        (["--data", "{data}", "--eval", "{data}", "--eval", "{data}"], "one --eval for each"),
        (["--data", "{tmp}"], "holds no manifest.json"),
        (["--data", "{data}", "--checkpoint", "base-model"], "NAME=FOLDER"),
        (["--data", "{data}", "--checkpoint", "base=nowhere"], "no such folder"),
    ],
)
def test_a_training_command_that_cannot_start_says_why(raw, tmp_path, capsys, scratch_doc, arguments, said):
    data = tmp_path / "data"
    assert run("convert", raw / "wiki", "--license", "Apache-2.0", "--out", data) == 0
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(scratch_doc), encoding="utf-8")
    filled = [argument.replace("{data}", str(data)).replace("{tmp}", str(tmp_path)) for argument in arguments]
    capsys.readouterr()
    assert run("train", recipe, *filled, "--out", tmp_path / "run") == 2
    assert said in capsys.readouterr().err and not (tmp_path / "run").exists()


def test_a_recipe_that_is_not_one_is_reported_not_run(raw, tmp_path, capsys):
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"spec": 1, "name": "x"}), encoding="utf-8")
    assert run("train", recipe, "--data", tmp_path, "--out", tmp_path / "run") == 2
    assert "error:" in capsys.readouterr().err
    assert run("train", tmp_path / "missing.yaml", "--data", tmp_path, "--out", tmp_path / "run") == 2


# ------------------------------------------------------------------ I22: finishing a conversion that stopped at its manifest


def test_a_conversion_whose_shards_cannot_be_read_back_is_finished_without_converting_again(raw, tmp_path, capsys, monkeypatch):
    import shutil

    from llmframework import ingest

    arguments = ["convert", raw / "wiki", "--license", "CC-BY-4.0", "--format", "docs", "--set", "min_chars=1"]
    assert run(*arguments, "--out", tmp_path / "whole") == 0
    wanted = load_manifest(tmp_path / "whole" / "manifest.json")
    assert not (tmp_path / "whole" / ingest.UNFINISHED).exists() and wanted.shards[0].lineage["options"]
    capsys.readouterr()

    def blocked(root, entries, **more):  # what Windows gives for a file antivirus has blocked
        raise OSError(22, "Invalid argument", str(Path(root) / entries[0]["path"]))

    built = ingest.build_manifest
    monkeypatch.setattr(ingest, "build_manifest", blocked)
    out = tmp_path / "stopped"
    assert run(*arguments, "--out", out) == 2
    said = capsys.readouterr().err
    assert "Traceback" not in said and "run the same command with --finish" in said and "[shard_unreadable]" in said
    assert "antivirus" in said and not (out / "manifest.json").exists() and (out / ingest.UNFINISHED).is_file()
    assert run(*arguments, "--out", out) == 2 and "Run the same command with --finish" in capsys.readouterr().err
    assert run(*arguments, "--out", out, "--finish") == 2, "still blocked: said again, and nothing is lost"
    assert "[shard_unreadable]" in capsys.readouterr().err

    monkeypatch.setattr(ingest, "build_manifest", built)
    monkeypatch.setattr(ingest, "_expand", lambda sources: pytest.fail("nothing is converted or looked for again"))
    assert run("convert", "--out", out, "--finish") == 0
    printed = capsys.readouterr().out
    assert "Nothing was converted again" in printed and wanted.id in printed
    assert load_manifest(out / "manifest.json").id == wanted.id and not (out / ingest.UNFINISHED).exists()
    verify_manifest(load_manifest(out / "manifest.json"), out)
    assert run("convert", "--out", out, "--finish") == 2 and "the conversion is finished" in capsys.readouterr().err
    monkeypatch.undo()

    # A folder left by a version that kept nothing: the shards themselves say where each record came from.
    old = tmp_path / "old"
    shutil.copytree(tmp_path / "whole" / "shards", old / "shards")
    assert run(*arguments, "--out", old, "--finish") == 0
    assert load_manifest(old / "manifest.json").id == wanted.id, "the manifest the conversion would have written"
    plain = tmp_path / "plain"
    assert run("convert", raw, "--license", "CC-BY-4.0", "--map", "text=body", "--out", plain) == 0
    shutil.copytree(plain / "shards", tmp_path / "plain-old" / "shards")
    assert run("convert", "--out", tmp_path / "plain-old", "--finish") == 0
    assert load_manifest(tmp_path / "plain-old" / "manifest.json").id == load_manifest(plain / "manifest.json").id
    capsys.readouterr()
    assert run("convert", "--out", tmp_path / "nothing", "--finish") == 2 and "holds no shards" in capsys.readouterr().err
    assert run("convert", "--finish") == 2 and "--finish needs the folder" in capsys.readouterr().err
