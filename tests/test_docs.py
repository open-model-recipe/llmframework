"""The README is checked like code: the recipe it tells people to write is a valid one,
and the commands it tells them to type exist."""

import re
import shlex
from pathlib import Path

import pytest

from llmframework import template
from llmframework.cli import parser
from llmframework.recipe import CheckpointInfo, TokenizerInfo, parse_recipe
from llmframework.stages import STAGE_KINDS

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


def test_the_quick_start_recipe_is_a_valid_recipe():
    yaml = pytest.importorskip("yaml")
    block = re.search(r"```yaml\n(# recipe\.yaml.*?)```", README, re.DOTALL).group(1)
    # All digits on purpose: quoted, as the README writes them, they stay text in YAML.
    filled = (block.replace("<the model's revision>", "1" * 40)
              .replace("<the hash of its tokenizer>", "2" * 64)
              .replace("<the manifest id of data>", "3" * 64))  # fmt: skip
    assert "<" not in filled.split("\n", 2)[2], "every placeholder in the recipe is one the walkthrough explains"
    recipe = parse_recipe(yaml.safe_load(filled))
    assert recipe.mode == "base" and [stage["name"] for stage in recipe.stages] == ["pretrain"]


def test_the_quick_start_recipe_is_the_one_the_recipe_command_writes():
    """The README shows what `recipe` writes for its example: 5310 text records and the options of its command."""
    yaml = pytest.importorskip("yaml")
    block = re.search(r"```yaml\n(# recipe\.yaml.*?)```", README, re.DOTALL).group(1)
    shown = yaml.safe_load(block)
    # The first `recipe` command in the README is the quick start's; later sections show others.
    typed = [parser().parse_args(line.split()) for line in re.findall(r"^python -m llmframework (recipe .+)$", README, re.MULTILINE)][0]
    data = [template.DataFolder(Path(typed.data[0]), "<the manifest id of data>", "text", 5310, ("CC-BY-4.0",))]
    checkpoint = CheckpointInfo("my-org/base-model", "<the model's revision>", "<the hash of its tokenizer>", 32000, "dense", "0" * 64,
                                "apache-2.0", 4096)  # fmt: skip
    assert typed.checkpoint == "my-org/base-model=checkpoints/base-model"
    written = template.build(data, checkpoint=checkpoint, name=typed.name, method=typed.method, max_seq_len=typed.max_seq_len,
                             batch_size=typed.batch_size, max_gpu_hours=typed.max_gpu_hours, validate=False)  # fmt: skip
    assert shown == written


def test_every_command_in_the_readme_is_one_the_tool_has():
    commands = re.findall(r"^python -m llmframework (.+)$", README, re.MULTILINE)
    assert len(commands) >= 4
    for command in commands:
        # Read as a shell reads it, so that a quoted argument may hold a space. Exits with an error if an option does not exist.
        parser().parse_args(shlex.split(command))


def test_every_stage_kind_the_readme_names_in_its_tables_exists():
    named = set(re.findall(r"^\| (?:\d|side) \| `(\w+)` \|", README, re.MULTILINE))
    assert named == {"pretrain", "sft", "dpo", "kto", "reward_model"} and named <= STAGE_KINDS


def test_links_inside_the_readme_lead_to_a_heading():
    headings = {re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-") for title in re.findall(r"^#+ (.+)$", README, re.MULTILINE)}
    for anchor in re.findall(r"\]\(#([^)]+)\)", README):
        assert anchor in headings, anchor
    for target in re.findall(r"\]\(((?:docs|tests|scripts)/[^)#]*)\)", README):
        assert (Path(__file__).parent.parent / target).exists(), target


# ------------------------------------------------------------------ the walkthroughs

ROOT = Path(__file__).parent.parent
WALKTHROUGHS = (ROOT / "docs" / "WALKTHROUGHS.md").read_text(encoding="utf-8")
SECTIONS = dict(re.findall(r"^## (\d+)\. .*?\n(.*?)(?=^## )", WALKTHROUGHS, re.MULTILINE | re.DOTALL))
CAPABILITIES = {
    "reference": frozenset({"base", "scratch", "dense", "moe", "matmulfree", "moe_upcycle", "ternary_experts", "full", "lora",
                            "pretrain", "sft"}),
    "llamafactory": frozenset({"base", "scratch", "dense", "full", "lora", "qlora", "pretrain", "sft", "dpo", "kto",
                               "reward_model"}),
}  # fmt: skip


def filled(block: str) -> str:
    """A recipe from the page with every placeholder replaced by a value of the right shape."""
    block = re.sub(r'revision: "<[^>]+>"', 'revision: "' + "1" * 40 + '"', block)
    counter = iter(range(2, 10))
    return re.sub(r'"<[^>]+>"', lambda _: '"' + str(next(counter)) * 64 + '"', block)


def recipes(text: str) -> list:
    yaml = pytest.importorskip("yaml")
    return [parse_recipe(yaml.safe_load(filled(block))) for block in re.findall(r"```yaml\n(# recipe.*?)```", text, re.DOTALL)]


def commands(text: str) -> list[list[str]]:
    return [line.split() for line in re.findall(r"^python -m llmframework (.+)$", text, re.MULTILINE)]


def test_there_is_a_walkthrough_for_each_way_of_training():
    assert sorted(SECTIONS, key=int) == [str(number) for number in range(1, 11)]
    assert len(recipes(WALKTHROUGHS)) == 9, "every walkthrough but the one-line change has a complete recipe"


@pytest.mark.parametrize("number", sorted(SECTIONS))
def test_every_command_of_a_walkthrough_is_one_the_tool_has(number):
    for command in commands(SECTIONS[number]):
        parser().parse_args(command)
    typed = [command[0] for command in commands(SECTIONS[number])]
    if typed and typed[-1] == "generate":  # trying the finished model comes after it
        typed = typed[:-1]
    assert number == "2" or typed[-1] == "train" or typed[-2:] == ["train", "pack"], "a walkthrough ends with a trained model"


@pytest.mark.parametrize("number", [number for number in sorted(SECTIONS) if number not in "26"])
def test_a_walkthrough_converts_what_it_trains_on_and_names_it_in_the_recipe(number):
    """One conversion for the training data and one for the held-out set of each manifest the recipe pins, and the
    train command is given a folder for each, in pairs."""
    (recipe,) = recipes(SECTIONS[number])
    typed = [parser().parse_args(command) for command in commands(SECTIONS[number])]
    converted = [arguments.out for arguments in typed if arguments.command == "convert"]
    # The first of each is the walkthrough's own; one for a smaller GPU may follow it.
    train = [arguments for arguments in typed if arguments.command == "train"][0]
    assert len(train.data) == len(train.eval) == len(recipe.manifest_ids)
    # Every folder trained on or judged on is converted, and nothing else is; a walkthrough may show
    # more than one way to convert a folder.
    assert set(converted) == set(train.data + train.eval) and len(converted) >= len(train.data + train.eval)
    written = [arguments for arguments in typed if arguments.command == "recipe"][0]
    assert (written.data, written.eval) == (train.data, train.eval), "the train command is the one `recipe` prints"
    assert train.out == f"runs/{recipe.name}" and written.name == recipe.name
    if recipe.mode == "base":
        assert train.checkpoint == [written.checkpoint] and written.checkpoint.startswith(f"{recipe.init['checkpoint']}=")
    else:
        assert train.tokenizer == written.tokenizer and not train.checkpoint and not written.checkpoint


@pytest.mark.parametrize("number", [number for number in sorted(SECTIONS) if number != "2"])
def test_the_recipe_a_walkthrough_shows_is_the_one_its_recipe_command_writes(number):
    """Stage for stage: names, kinds, methods, settings and gates, and the model, budget and guardrails. Only the
    ids and the number of steps between checkpoints, which depend on the data, are the reader's own."""
    yaml = pytest.importorskip("yaml")
    (block,) = re.findall(r"```yaml\n(# recipe.*?)```", SECTIONS[number], re.DOTALL)
    shown = yaml.safe_load(filled(block))
    typed = [arguments for arguments in map(parser().parse_args, commands(SECTIONS[number])) if arguments.command == "recipe"][0]
    kinds = {"pretrain": "text", "sft": "conversation", "dpo": "preference", "kto": "feedback"}
    assert len(typed.data) == len(shown["stages"])
    data = [template.DataFolder(Path(folder), str(index) * 64, kinds[stage["kind"]], 4000, ("MIT",))
            for index, (folder, stage) in enumerate(zip(typed.data, shown["stages"]))]  # fmt: skip
    named = typed.checkpoint.split("=", 1)[0] if typed.checkpoint else "my-org/base-model"
    checkpoint = CheckpointInfo(named, "1" * 40, "2" * 64, 32000, "dense", "3" * 64, "apache-2.0", 4096)
    written = template.build(
        data, checkpoint=checkpoint if typed.checkpoint else None, tokenizer=None if typed.checkpoint else TokenizerInfo("4" * 64, 32000),
        name=typed.name, method=typed.method, max_seq_len=typed.max_seq_len, batch_size=typed.batch_size,
        max_gpu_hours=typed.max_gpu_hours, moe=typed.moe, d_model=typed.d_model, n_layers=typed.n_layers, n_heads=typed.n_heads,
        matmulfree=typed.matmulfree, ternary_experts=typed.ternary_experts,
    )  # fmt: skip

    def comparable(document):
        stages = [{**{key: value for key, value in stage.items() if key != "data"},
                   "params": {key: value for key, value in stage["params"].items() if key != "checkpoint_every"}}
                  for stage in document["stages"]]  # fmt: skip
        init = {key: value for key, value in document["init"].items() if key not in ("revision", "tokenizer_sha256")}
        return {"name": document["name"], "init": init, "budget": document["budget"], "abort": document["abort"], "stages": stages}

    assert comparable(shown) == comparable(written)
    assert [("data" in stage) for stage in shown["stages"]] == [("data" in stage) for stage in written["stages"]]


def test_the_commands_for_a_smaller_gpu_train_the_recipe_they_write():
    """Walkthrough 10's second recipe: its train command is given the file, folders and model it names, the settings
    the reader adds are ones a stage has, and the line shown is the one the command writes plus those two."""
    yaml = pytest.importorskip("yaml")
    typed = [parser().parse_args(command) for command in commands(SECTIONS["10"])]
    written = [arguments for arguments in typed if arguments.command == "recipe"][1]
    train = [arguments for arguments in typed if arguments.command == "train"][1]
    pack, generate = typed[-2:]
    assert (written.ternary_experts, written.expert_layers, written.batch_size, written.max_seq_len) == (2, "last:1", 1, 512)
    assert train.recipe == written.out and (train.data, train.eval) == (written.data, written.eval)
    assert train.checkpoint == [written.checkpoint] and train.out == f"runs/{written.name}"
    assert (pack.command, pack.model) == ("pack", f"{train.out}/01-sft/export") and (generate.command, generate.model) == ("generate", pack.out)
    (line,) = re.findall(r"^ +(params: \{.*max_steps.*\})$", SECTIONS["10"], re.MULTILINE)
    shown = yaml.safe_load(line)["params"]
    checkpoint = CheckpointInfo("Qwen/Qwen2.5-Coder-3B", "1" * 40, "2" * 64, 151936, "dense", "3" * 64, "other", 32768)
    recipe = template.build([template.DataFolder(Path("data/answers"), "0" * 64, "conversation", 2_600_000, ("CC-BY-SA-4.0",))],
                            checkpoint=checkpoint, tokenizer=None, name=written.name, method=written.method, max_seq_len=512,
                            batch_size=1, max_gpu_hours=written.max_gpu_hours, ternary_experts=2, expert_layers=[35])  # fmt: skip
    assert shown == {**recipe["stages"][0]["params"], "autocast": "bf16", "max_steps": 2000}
    parse_recipe({**recipe, "stages": [{**recipe["stages"][0], "params": shown}]})


def test_walkthrough_10_gives_every_command_for_a_container_too():
    """The same commands, word for word; training and writing text are given the GPU, and writing text a terminal."""
    section = SECTIONS["10"]
    plain = re.findall(r"^python -m llmframework (.+)$", section, re.MULTILINE)
    contained = dict(reversed(pair) for pair in re.findall(r"^docker run --rm (.*?)-v \$\{PWD\}:/work llmframework (.+)$", section, re.MULTILINE))
    assert set(contained) == set(plain) and len(plain) > 10
    for command, flags in contained.items():
        wanted = {"generate": "-it --gpus all ", "train": "--gpus all "}.get(command.split()[0], "")
        assert flags == wanted, command


def test_every_stage_of_every_walkthrough_goes_to_a_backend_that_can_run_it():
    from llmframework.backends.base import stage_method
    from llmframework.cli import choose_backend

    seen = set()
    for recipe in recipes(WALKTHROUGHS):
        transforms = {transform["kind"] for transform in recipe.init.get("transforms") or ()}
        family = "moe" if transforms else recipe.init.get("blueprint", {}).get("family", "dense")
        for stage in recipe.stages:
            chosen = choose_backend(recipe, stage["name"], "dense", CAPABILITIES, gpu=True)
            needs = {recipe.mode, family, stage_method(recipe, stage), stage["kind"], *transforms}
            assert needs <= CAPABILITIES[chosen], (recipe.name, stage["name"], chosen)
            seen.add((stage["kind"], stage_method(recipe, stage), chosen))
    assert {("sft", "lora", "llamafactory"), ("dpo", "lora", "llamafactory"), ("pretrain", "full", "reference")} <= seen


def test_an_moe_walkthrough_sets_the_guardrail_it_says_is_required():
    for number in "67":
        (recipe,) = recipes(SECTIONS[number])
        first = recipe.stages[0]
        assert recipe.guardrail(first["name"]).min_router_entropy > 0 and first["method"] == "full"


def test_every_error_the_walkthroughs_explain_is_one_the_tool_raises():
    table = WALKTHROUGHS[WALKTHROUGHS.index("## When a command stops with an error"):]
    codes = set(re.findall(r"`([a-z]+(?:_[a-z]+)+)`", "\n".join(line.split("|")[1] for line in table.splitlines() if line.startswith("| `"))))
    assert len(codes) >= 8
    source = "\n".join(file.read_text(encoding="utf-8") for file in (ROOT / "src" / "llmframework").rglob("*.py"))
    for code in codes:
        assert f'"{code}"' in source, code


def test_links_between_the_documents_lead_somewhere():
    headings = {re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-") for title in re.findall(r"^#+ (.+)$", WALKTHROUGHS, re.MULTILINE)}
    for anchor in re.findall(r"\]\(#([^)]+)\)", WALKTHROUGHS):
        assert anchor in headings, anchor


def test_the_container_image_holds_the_commands_the_documents_run_in_it():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'ENTRYPOINT ["llmframework"]' in dockerfile and "WORKDIR /work" in dockerfile and "gcc libc6-dev" in dockerfile
    for script in re.findall(r"llmframework (/opt/llmframework/\S+)", README):
        assert (ROOT / script.removeprefix("/opt/llmframework/")).is_file(), script
        assert "COPY scripts /opt/llmframework/scripts" in dockerfile
    for text in (README, WALKTHROUGHS):
        for line in re.findall(r"^docker run .*$", text, re.MULTILINE):
            assert " llmframework " in line + " ", line
