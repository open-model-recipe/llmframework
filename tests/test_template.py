"""§2.1 W1–W5: the `recipe` command writes the recipe for the data and the model at hand,
and `install.py` installs everything a command needs and checks that it is there."""

import importlib.util
import json
from pathlib import Path

import pytest

from llmframework import template
from llmframework.cli import main
from llmframework.ingest import Source, convert
from llmframework.recipe import CheckpointInfo, TokenizerInfo, parse_recipe

ROOT = Path(__file__).parent.parent
CHECKPOINT = CheckpointInfo("my-org/base-model", "1" * 40, "2" * 64, 32000, "dense", "3" * 64, "apache-2.0", 4096)
TOKENIZER = TokenizerInfo("4" * 64, 32000)
LINES = {
    "text": {"text": "Some text to learn from."},
    "conversation": {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]},
    "preference": {"messages": [{"role": "user", "content": "Hi"}], "chosen": "Hello, how can I help?", "rejected": "What?"},
    "feedback": {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}], "label": True},
}


def run(*arguments):
    return main([str(argument) for argument in arguments])


def folder(tmp_path, name, kind, count=40, license="MIT"):
    """A folder as `convert` writes it, holding ``count`` records of one kind."""
    raw = tmp_path / f"raw-{name.replace('/', '-')}.jsonl"
    raw.write_text("".join(json.dumps({**LINES[kind], "n": f"{name} {number}"}) + "\n" for number in range(count)), encoding="utf-8")
    convert([Source(raw, license)], tmp_path / name)
    return template.read_data_folder(tmp_path / name)


# ------------------------------------------------------------------ W1: stages from the data


def test_a_stage_for_each_kind_of_data_in_the_order_they_train(tmp_path):
    """W1: what the model knows, then how it answers, then which answers it prefers,
    whatever order the folders are named in."""
    votes, chats, books = folder(tmp_path, "votes", "preference"), folder(tmp_path, "chats", "conversation"), folder(tmp_path, "books", "text")
    recipe = parse_recipe(template.build([votes, chats, books], checkpoint=CHECKPOINT))
    assert [(stage["name"], stage["kind"], stage["method"]) for stage in recipe.stages] == [
        ("pretrain", "pretrain", "lora"), ("sft", "sft", "lora"), ("dpo", "dpo", "lora")]  # fmt: skip
    assert [recipe.manifest_of(name) for name in ("pretrain", "sft", "dpo")] == [books.manifest_id, chats.manifest_id, votes.manifest_id]
    assert recipe.manifest_id == books.manifest_id, "the recipe's own data is its first stage's"
    assert [folder.path.name for folder in template.ordered_folders([votes, chats, books])] == ["books", "chats", "votes"]


def test_ratings_train_a_kto_stage_and_two_folders_of_a_kind_are_two_stages(tmp_path):
    data = [folder(tmp_path, "My Books", "text"), folder(tmp_path, "docs", "text"), folder(tmp_path, "ratings", "feedback")]
    document = template.build(data, checkpoint=CHECKPOINT)
    assert [stage["name"] for stage in document["stages"]] == ["pretrain-my-books", "pretrain-docs", "kto"]
    assert [gate["metric"] for gate in document["stages"][-1]["exit_gate"]] == ["eval_loss"], "kto reports no accuracy"


def test_the_values_a_recipe_pins_are_read_not_typed(tmp_path):
    """W2: the manifest ids, the checkpoint's revision and tokenizer hash, and the licences
    of the data and of the model."""
    chats = folder(tmp_path, "chats", "conversation", license="CC-BY-4.0")
    document = template.build([chats, folder(tmp_path, "votes", "preference")], checkpoint=CHECKPOINT)
    assert document["init"] == {"mode": "base", "checkpoint": "my-org/base-model", "revision": "1" * 40, "tokenizer_sha256": "2" * 64}
    assert document["data"] == {"manifest": chats.manifest_id, "licenses": ["CC-BY-4.0", "MIT", "Apache-2.0"]}
    assert document["name"] == "base-model-tuned"
    unlicensed = CheckpointInfo("m", "1" * 40, "2" * 64, 32000, "dense", "3" * 64, "UNKNOWN", 4096)
    assert template.build([chats], checkpoint=unlicensed)["data"]["licenses"] == ["CC-BY-4.0"]
    assert template.model_license(unlicensed) is None and template.model_license(CHECKPOINT) == "Apache-2.0"


def test_stage_settings_follow_the_kind_and_the_size_of_the_data(tmp_path):
    chats, votes = folder(tmp_path, "chats", "conversation", count=4000), folder(tmp_path, "votes", "preference", count=10)
    sft, dpo = template.build([chats, votes], checkpoint=CHECKPOINT, max_gpu_hours=6)["stages"]
    assert sft["params"] == {"batch_size": 4, "epochs": 3, "checkpoint_every": 250, "learning_rate": 2.0e-4}
    assert dpo["params"] == {"batch_size": 2, "epochs": 2, "checkpoint_every": 10, "learning_rate": 5.0e-5}, "half the batch: two replies each"
    assert [gate["metric"] for gate in dpo["exit_gate"]] == ["eval_loss", "eval_accuracy"]
    assert sft["max_seq_len"] == dpo["max_seq_len"] == 1024
    big = template.build([chats], checkpoint=CHECKPOINT, batch_size=1)["stages"][0]["params"]
    assert big["batch_size"] == 1 and big["checkpoint_every"] == 500


# ------------------------------------------------------------------ W3: the options


def test_the_method_and_the_context_are_options_and_the_model_limits_the_context(tmp_path):
    chats = folder(tmp_path, "chats", "conversation")
    document = template.build([chats], checkpoint=CHECKPOINT, method="qlora", max_seq_len=2048, name="mine")
    assert (document["stages"][0]["method"], document["stages"][0]["max_seq_len"], document["name"]) == ("qlora", 2048, "mine")
    short = CheckpointInfo("m", "1" * 40, "2" * 64, 32000, "dense", "3" * 64, "MIT", 512)
    assert template.build([chats], checkpoint=short)["stages"][0]["max_seq_len"] == 512, "no more than the model reads"
    with pytest.raises(ValueError, match="reads at most 512 tokens"):
        template.build([chats], checkpoint=short, max_seq_len=1024)


def test_a_tokenizer_in_place_of_a_checkpoint_trains_a_new_model(tmp_path):
    books, chats = folder(tmp_path, "books", "text"), folder(tmp_path, "chats", "conversation")
    document = template.build([chats, books], tokenizer=TOKENIZER, d_model=256, n_layers=4, n_heads=4)
    recipe = parse_recipe(document)
    assert recipe.mode == "scratch" and document["init"]["tokenizer_sha256"] == "4" * 64
    assert document["init"]["blueprint"] == {"family": "dense", "vocab_size": 32000, "d_model": 256, "n_layers": 4, "n_heads": 4,
                                             "max_seq_len": 1024}  # fmt: skip
    first, second = document["stages"]
    assert (first["kind"], first["method"], second["kind"], second["method"]) == ("pretrain", "full", "sft", "lora")
    assert first["params"] == {"batch_size": 16, "epochs": 1, "checkpoint_every": 10}, "a new model follows the schedule in init"
    assert document["name"] == "my-model"


def test_experts_make_a_new_model_moe_and_convert_a_checkpoint(tmp_path):
    books, chats = folder(tmp_path, "books", "text"), folder(tmp_path, "chats", "conversation")
    new = template.build([books], tokenizer=TOKENIZER, moe=8)
    assert new["init"]["blueprint"]["family"] == "moe" and new["init"]["blueprint"]["moe"] == {"experts": 8, "top_k": 2}
    assert new["abort"]["min_router_entropy"] == 0.5
    converted = template.build([books, chats], checkpoint=CHECKPOINT, moe=4)
    assert converted["init"]["transforms"] == [{"kind": "moe_upcycle", "experts": 4, "top_k": 2, "acknowledge": "architecture-change"}]
    first, second = converted["stages"]
    assert (first["method"], second["method"]) == ("full", "lora"), "all of a converted model is trained first"
    assert first["exit_gate"][-1] == {"metric": "router_entropy", "higher_is_better": True, "floor": 0.6}
    assert parse_recipe(converted).guardrail(first["name"]).min_router_entropy == 0.5


@pytest.mark.parametrize(
    "options, said",
    [
        ({}, "one of the two"),
        ({"checkpoint": CHECKPOINT, "tokenizer": TOKENIZER}, "one of the two"),
        ({"checkpoint": CHECKPOINT, "method": "freeze"}, "method must be one of"),
        ({"checkpoint": CHECKPOINT, "moe": 1}, "2 experts or more"),
        ({"checkpoint": CHECKPOINT, "max_seq_len": 0}, "1 or more"),
    ],
)
def test_options_that_cannot_be_used_are_refused(tmp_path, options, said):
    with pytest.raises(ValueError, match=said):
        template.build([folder(tmp_path, "chats", "conversation")], **options)


def test_data_that_cannot_train_a_stage_is_refused(tmp_path):
    chats = folder(tmp_path, "chats", "conversation")
    with pytest.raises(ValueError, match="hold the same data"):
        template.build([chats, chats], checkpoint=CHECKPOINT)
    with pytest.raises(ValueError, match="needs data"):
        template.build([], checkpoint=CHECKPOINT)
    with pytest.raises(ValueError, match="no manifest.json"):
        template.read_data_folder(tmp_path)
    raw = tmp_path / "mixed.jsonl"
    raw.write_text(json.dumps(LINES["text"]) + "\n", encoding="utf-8")
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps(LINES["conversation"]) + "\n", encoding="utf-8")
    convert([Source(raw, "MIT"), Source(other, "Apache-2.0")], tmp_path / "mixed")
    with pytest.raises(ValueError, match="more than one kind of record"):
        template.read_data_folder(tmp_path / "mixed")
    convert([Source(raw, None)], tmp_path / "unlicensed")
    with pytest.raises(ValueError, match="no records that can be trained on"):
        template.read_data_folder(tmp_path / "unlicensed")


# ------------------------------------------------------------------ W4: the file


def test_the_file_reads_back_as_the_same_recipe(tmp_path):
    """W4: what is written is YAML a person can edit, and it is the recipe that was built."""
    yaml = pytest.importorskip("yaml")
    data = [folder(tmp_path, "books", "text"), folder(tmp_path, "chats", "conversation"), folder(tmp_path, "votes", "preference")]
    for document in (
        template.build(data, checkpoint=CHECKPOINT),
        template.build(data, checkpoint=CHECKPOINT, moe=4, method="qlora"),
        template.build(data, tokenizer=TOKENIZER, moe=8, name="yes"),
    ):
        text = template.to_yaml(document, ["a comment", ""])
        assert yaml.safe_load(text) == document
        assert text.startswith("# a comment\n#\nspec: 1\n")
        assert f'manifest: "{data[0].manifest_id}"' in text, "ids are in quotes, so one made of digits stays text"
        assert "learning_rate: 5.0e-05" in text or "peak_lr: 0.0003" in text, "a number YAML reads as a number"
    assert 'name: "yes"' in template.to_yaml({"name": "yes"}) and "x: [a, 1, true, null]" in template.to_yaml({"x": ["a", 1, True, None]})


def checkpoint_folder(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(["the cat sat on the mat"], tokenizers.trainers.BpeTrainer(vocab_size=40, special_tokens=["<unk>"]))
    model = tmp_path / "checkpoints" / "base-model"
    model.mkdir(parents=True)
    tokenizer.save(str(model / "tokenizer.json"))
    (model / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": tokenizer.get_vocab_size(),
                                                   "max_position_embeddings": 256}), encoding="utf-8")  # fmt: skip
    (model / "README.md").write_text("---\nlicense: apache-2.0\n---\n", encoding="utf-8")
    return model


def test_the_command_writes_a_recipe_and_the_train_command_to_type(tmp_path, capsys, monkeypatch):
    yaml = pytest.importorskip("yaml")
    model = checkpoint_folder(tmp_path)
    for name, kind in (("data/chats", "conversation"), ("data/votes", "preference"), ("eval/chats", "conversation"), ("eval/votes", "preference")):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        folder(tmp_path, name, kind)
    monkeypatch.chdir(tmp_path)
    assert run("recipe", "--data", "data/votes", "--data", "data/chats", "--eval", "eval/votes", "--eval", "eval/chats",
               "--checkpoint", "my-org/base-model=checkpoints/base-model") == 0  # fmt: skip
    printed = capsys.readouterr().out
    assert "Wrote recipe.yaml: 2 stage(s), adapting my-org/base-model." in printed
    assert ("python -m llmframework train recipe.yaml --data data/chats --eval eval/chats --data data/votes --eval eval/votes "
            "--out runs/base-model-tuned --checkpoint my-org/base-model=checkpoints/base-model") in printed  # fmt: skip
    recipe = parse_recipe(yaml.safe_load((tmp_path / "recipe.yaml").read_text(encoding="utf-8")))
    assert [stage["kind"] for stage in recipe.stages] == ["sft", "dpo"] and recipe.stages[0]["max_seq_len"] == 256
    assert recipe.init["checkpoint"] == "my-org/base-model" and "Apache-2.0" in recipe.license_policy.allowed

    assert run("recipe", "--data", "data/chats", "--checkpoint", model) == 2
    assert "never written over" in capsys.readouterr().err
    assert run("recipe", "--data", "data/chats", "--tokenizer", model / "tokenizer.json", "--moe", 4, "--out", "new/recipe.json") == 0
    printed = capsys.readouterr().out
    assert "training a new model from scratch, as a mixture of 4 experts" in printed and "Add --eval DIR" in printed
    assert parse_recipe(json.loads((tmp_path / "new" / "recipe.json").read_text(encoding="utf-8"))).mode == "scratch"


@pytest.mark.parametrize(
    "arguments, said",
    [
        ([], "one of the two"),
        (["--checkpoint", "{model}", "--tokenizer", "{model}/tokenizer.json"], "one of the two"),
        (["--checkpoint", "nowhere"], "has no config.json"),
        (["--tokenizer", "nowhere.json"], "no such file or folder"),
        (["--checkpoint", "{model}", "--eval", "a", "--eval", "b"], "one --eval for each"),
        (["--checkpoint", "{model}", "--max-seq-len", "9999"], "reads at most 256 tokens"),
    ],
)
def test_a_recipe_that_cannot_be_written_says_why_and_writes_nothing(tmp_path, capsys, arguments, said):
    model = checkpoint_folder(tmp_path)
    folder(tmp_path, "data", "conversation")
    filled = [argument.replace("{model}", model.as_posix()) for argument in arguments]
    assert run("recipe", "--data", tmp_path / "data", *filled, "--out", tmp_path / "recipe.yaml") == 2
    assert said in capsys.readouterr().err and not (tmp_path / "recipe.yaml").exists()


def test_a_model_that_states_no_licence_is_pointed_out(tmp_path, capsys):
    model = checkpoint_folder(tmp_path)
    (model / "README.md").unlink()
    folder(tmp_path, "data", "conversation")
    assert run("recipe", "--data", tmp_path / "data", "--checkpoint", model, "--out", tmp_path / "recipe.yaml") == 0
    assert "states no licence" in capsys.readouterr().out


# ------------------------------------------------------------------ install.py: everything, then a check


@pytest.fixture
def installer():
    spec = importlib.util.spec_from_file_location("installer", ROOT / "install.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ALL = {name: "1.0" for name, *_ in (
    ("llmframework",), ("PyTorch",), ("transformers",), ("PEFT",), ("tokenizers",), ("LLaMA-Factory",), ("PyYAML",),
    ("pypdf",), ("openpyxl",), ("xlrd",), ("bitsandbytes",), ("mmfreelm",))}  # fmt: skip
GPU = {"usable": True, "name": "A GPU", "problem": None}
NO_GPU = {"usable": False, "name": None, "problem": "PyTorch 2.16.0+cpu is a CPU-only build."}


def test_the_installer_checks_every_part_a_command_needs(installer):
    """W5: what `pip install` is asked for is what the project declares, and each part is checked."""
    assert {name for name, *_ in installer.PARTS} == set(ALL)
    declared = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for needed in ("llamafactory", "bitsandbytes", "tokenizers", "pyyaml", "pypdf", "openpyxl", "xlrd", "pytest"):
        assert f'"{needed}' in declared, needed
    assert all((ROOT / "src" / "llmframework").is_dir() for _ in [0]) and installer.HERE == ROOT


def test_the_installer_installs_in_order_and_stops_at_a_failure(installer, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(installer, "_needs_compiler", lambda: True)
    monkeypatch.setattr(installer, "probe", lambda: {"found": ALL, "gpu": GPU})
    monkeypatch.setattr(installer.subprocess, "call", lambda command, **_: ran.append(command) or 0)
    monkeypatch.setattr(installer, "install_kernels", lambda: ran.append("the GPU kernels for MatMul-free models"))
    assert installer.main(["--older-gpu"]) == 0
    python = installer.sys.executable
    assert ran == [
        ["apt-get", "update", "-qq"],
        ["apt-get", "install", "-y", "-qq", "--no-install-recommends", "gcc"],
        [python, "-m", "pip", "install", "torch==2.14.1", "torchvision", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cu126"],
        [python, "-m", "pip", "install", "-e", f"{ROOT}[dev]"],
        "the GPU kernels for MatMul-free models",
    ], "the PyTorch asked for goes in before the project, so pip keeps it; the kernels go in last, once PyTorch is there"
    ran.clear()
    assert installer.main(["--no-mmfreelm"]) == 0 and "the GPU kernels for MatMul-free models" not in ran
    assert "Ready. Commands are typed as:  python -m llmframework <command>" in capsys.readouterr().out

    ran.clear()
    monkeypatch.setattr(installer.subprocess, "call", lambda command, **_: ran.append(command) or 1)
    assert installer.main([]) == 1 and len(ran) == 1, "a step that fails ends the installation"
    assert "not complete" in capsys.readouterr().out


def test_the_check_names_what_is_missing_and_says_what_the_gpu_can_do(installer, monkeypatch, capsys):
    text, ready = installer.report({"found": ALL, "gpu": GPU}, compiler=True, linux=True)
    assert ready and "GPU: A GPU. PyTorch can train on it." in text and "C compiler     found" in text
    without = {name: version for name, version in ALL.items() if name not in ("LLaMA-Factory", "bitsandbytes")}
    text, ready = installer.report({"found": without, "gpu": NO_GPU}, compiler=False, linux=False)
    assert not ready and "LLaMA-Factory  MISSING: needed for QLoRA, DPO, KTO and reward models" in text
    assert "bitsandbytes   not installed" in text and "Not ready: LLaMA-Factory missing" in text, "QLoRA alone is not everything"
    assert "CPU-only build" in text and "python install.py --older-gpu" in text and "C compiler" not in text
    # 7-Zip is a program, not a library: pip cannot install it, so the check says whether it is here.
    monkeypatch.setattr(installer, "_seven_zip", lambda: False)
    text, ready = installer.report({"found": ALL, "gpu": GPU}, compiler=True, linux=False)
    assert ready and "7-Zip          not found: needed only to read .7z archives" in text, "not having it stops nothing else"
    monkeypatch.setattr(installer, "_seven_zip", lambda: True)
    assert "7-Zip          found" in installer.report({"found": ALL, "gpu": GPU}, compiler=True, linux=False)[0]

    ran = []
    monkeypatch.setattr(installer, "probe", lambda: {"found": without, "gpu": NO_GPU})
    monkeypatch.setattr(installer.subprocess, "call", lambda command, **_: ran.append(command) or 0)
    assert installer.main(["--check"]) == 1 and ran == [], "--check installs nothing"
    assert installer.main(["--bogus"]) == 2 and installer.main(["--help"]) == 0
    capsys.readouterr()


def test_the_check_is_run_for_real_on_this_python(installer):
    """The probe starts a new Python: what it finds is what a command would find."""
    state = installer.probe()
    assert state["found"].get("llmframework") and set(state["gpu"]) == {"usable", "name", "problem"}


def test_a_clone_that_cannot_be_written_to_is_installed_from_a_copy(installer, monkeypatch):
    ran = []
    monkeypatch.setattr(installer.os, "access", lambda path, mode: False)
    monkeypatch.setattr(installer, "_needs_compiler", lambda: False)
    monkeypatch.setattr(installer.shutil, "copytree", lambda source, target, ignore=None: ran.append(("copy", source)))
    monkeypatch.setattr(installer, "install_kernels", lambda: None)
    monkeypatch.setattr(installer.subprocess, "call", lambda command, **_: ran.append(command) or 0)
    assert installer.install(None)
    assert ran[0] == ("copy", ROOT) and ran[1][:4] == [installer.sys.executable, "-m", "pip", "install"]
    assert "-e" not in ran[1] and ran[1][-1].endswith("llmframework[dev]") and str(ROOT) not in ran[1][-1]


STORE_PYTHON = (r"C:\Users\someone\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0"
                r"\LocalCache\local-packages\Python313\site-packages")


def test_a_python_whose_packages_folder_is_too_long_for_windows_is_refused_before_anything_is_downloaded(installer, monkeypatch, capsys):
    assert installer.too_long(STORE_PYTHON, windows=True, long_paths=False), "the Microsoft Store's Python"
    assert not installer.too_long(STORE_PYTHON, windows=True, long_paths=True), "long paths are turned on"
    assert not installer.too_long(STORE_PYTHON, windows=False, long_paths=False)
    assert not installer.too_long(r"C:\llmvenv\Lib\site-packages", windows=True, long_paths=False)
    assert not installer.too_long(r"C:\Users\someone\AppData\Local\Programs\Python\Python313\Lib\site-packages",
                                  windows=True, long_paths=False)  # fmt: skip

    ran = []
    monkeypatch.setattr(installer, "packages_folder", lambda: STORE_PYTHON)
    monkeypatch.setattr(installer, "long_paths", lambda: False)
    monkeypatch.setattr(installer.os, "name", "nt")
    monkeypatch.setattr(installer.subprocess, "call", lambda step, **_: ran.append(step) or 0)
    assert installer.main(["--older-gpu"]) == 2 and ran == [], "nothing is installed"
    said = capsys.readouterr().out
    assert "too long for Windows" in said and STORE_PYTHON in said and "Nothing was installed" in said
    assert "python install.py --older-gpu --venv C:\\llmvenv" in said
    assert "C:\\llmvenv\\Scripts\\python -m llmframework <command>" in said
    assert installer.main(["--torch", "torch==2.14.1 --index-url https://example.invalid/whl", "--no-mmfreelm"]) == 2
    assert 'python install.py --torch "torch==2.14.1 --index-url https://example.invalid/whl" --no-mmfreelm --venv' in capsys.readouterr().out


def test_an_environment_in_a_short_path_is_made_and_installed_into_by_one_command(installer, monkeypatch, capsys, tmp_path):
    ran = []
    folder = tmp_path / "env"
    python = installer.environment_python(str(folder), installer.os.name == "nt")

    def call(step, **_):
        ran.append([str(word) for word in step])
        if step[1:3] == ["-m", "venv"]:  # what `python -m venv` leaves behind
            python.parent.mkdir(parents=True)
            python.write_bytes(b"")
        return 0

    monkeypatch.setattr(installer.subprocess, "call", call)
    assert installer.main(["--older-gpu", "--venv", str(folder), "--torch", "torch==2.14.1 --index-url https://example.invalid/whl"]) == 0
    assert ran[0] == [installer.sys.executable, "-m", "venv", str(folder)]
    assert ran[1] == [str(python), str(installer.HERE / "install.py"), "--older-gpu", "--torch",
                      "torch==2.14.1 --index-url https://example.invalid/whl"]  # fmt: skip
    assert f"{python} -m llmframework <command>" in capsys.readouterr().out
    ran.clear()
    assert installer.main(["--venv", str(folder), "--check"]) == 0
    assert len(ran) == 1 and ran[0][2:] == ["--check"], "an environment that is there is used as it is"


def test_the_container_image_is_installed_by_the_same_script(installer):
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "RUN python /opt/llmframework/install.py" in dockerfile and "install.py /opt/llmframework/" in dockerfile
    assert "gcc libc6-dev 7zip" in dockerfile, "the image can compile a GPU kernel and read a .7z archive"


def test_the_gpu_kernels_for_matmulfree_models_are_installed_where_they_can_run(installer):
    """Q4: from their repository at one commit, after PyTorch, and on Windows with the Triton that PyTorch's version asks for."""
    python = "python"
    build = [[python, "-m", "pip", "install", "einops", "setuptools", "wheel"],
             [python, "-m", "pip", "install", "--no-build-isolation", "--no-deps", installer.MMFREELM]]  # fmt: skip
    assert installer.MMFREELM.startswith("git+https://github.com/ridgerchu/matmulfreellm@") and len(installer.MMFREELM.rsplit("@", 1)[1]) == 40
    assert installer.kernel_steps(python, "linux", "2.14.1+cu126", None, True) == (build, None), "Linux: PyTorch brings Triton"
    steps, why = installer.kernel_steps(python, "win32", "2.9.1+cu128", [8, 9], True)
    assert why is None and steps == [[python, "-m", "pip", "install", "-U", "triton-windows>=3.5,<3.6"], *build]
    assert installer.kernel_steps(python, "win32", "2.6.0", [7, 5], True)[0][0][-1] == "triton-windows>=3.2,<3.3"
    assert installer.kernel_steps(python, "win32", "2.14.1+cu126", [8, 6], True)[0][0][-1] == "triton-windows>=3.10,<3.11"
    for platform, version, capability, git, reason in (
        ("win32", "2.14.1+cu126", [6, 1], True, "does not support a GTX 10-series card or older"),  # a GTX 1080 Ti
        ("win32", "2.9.1+cu128", [7, 5], True, "only with PyTorch 2.6 or older"),  # an RTX 2080
        ("win32", "2.16.0+cpu", None, True, "cannot use a GPU here"),
        ("win32", "2.3.1", [8, 9], True, "PyTorch 2.4 or newer"),
        ("darwin", "2.9.0", None, True, "Linux or Windows with an NVIDIA GPU"),
        ("linux", "2.9.0", [8, 9], False, "git was not found"),
    ):
        assert installer.kernel_steps(python, platform, version, capability, git)[0] == []
        assert reason in installer.kernel_steps(python, platform, version, capability, git)[1]


def test_kernels_that_cannot_be_installed_never_fail_the_installation(installer, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(installer, "_needs_compiler", lambda: False)
    monkeypatch.setattr(installer, "probe", lambda: {"found": {name: version for name, version in ALL.items() if name != "mmfreelm"}, "gpu": GPU})
    monkeypatch.setattr(installer, "kernel_steps", lambda *_: ([["pip", "install", "kernels"], ["never", "reached"]], None))
    monkeypatch.setattr(installer.subprocess, "call", lambda command, **_: ran.append(command) or (1 if command[-1] == "kernels" else 0))
    assert installer.main([]) == 0, "everything a command needs is there"
    assert ran[-1] == ["pip", "install", "kernels"], "it stops at the step that failed"
    said = capsys.readouterr().out
    assert "were not installed: the command above failed" in said and "trained by this project's own code" in said
    assert "mmfreelm       not installed: needed for training a MatMul-free model faster on a GPU" in said and "Ready." in said

    monkeypatch.setattr(installer, "kernel_steps", lambda *_: ([], "its kernels need Linux or Windows with an NVIDIA GPU"))
    assert installer.main([]) == 0 and "were not installed: its kernels need Linux or Windows" in capsys.readouterr().out
