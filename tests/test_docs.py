"""The README is checked like code: the recipe it tells people to write is a valid one,
and the commands it tells them to type exist."""

import re
from pathlib import Path

import pytest

from llmframework.cli import parser
from llmframework.recipe import parse_recipe
from llmframework.stages import STAGE_KINDS

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


def test_the_quick_start_recipe_is_a_valid_recipe():
    yaml = pytest.importorskip("yaml")
    block = re.search(r"```yaml\n(# recipe\.yaml\n.*?)```", README, re.DOTALL).group(1)
    # All digits on purpose: quoted, as the README writes them, they stay text in YAML.
    filled = (block.replace("<revision printed by describe>", "1" * 40)
              .replace("<tokenizer_sha256 printed by describe>", "2" * 64)
              .replace("<manifest id printed by convert>", "3" * 64))  # fmt: skip
    assert "<" not in filled, "every placeholder in the recipe is one the walkthrough explains"
    recipe = parse_recipe(yaml.safe_load(filled))
    assert recipe.mode == "base" and [stage["name"] for stage in recipe.stages] == ["adapt"]


def test_every_command_in_the_readme_is_one_the_tool_has():
    commands = re.findall(r"^python -m llmframework (.+)$", README, re.MULTILINE)
    assert len(commands) >= 4
    for command in commands:
        parser().parse_args(command.split())  # exits with an error if an option does not exist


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
SECTIONS = dict(re.findall(r"^## (\d)\. .*?\n(.*?)(?=^## )", WALKTHROUGHS, re.MULTILINE | re.DOTALL))
CAPABILITIES = {
    "reference": frozenset({"base", "scratch", "dense", "moe", "moe_upcycle", "full", "lora", "pretrain", "sft"}),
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
    assert sorted(SECTIONS) == list("1234567")
    assert len(recipes(WALKTHROUGHS)) == 6, "every walkthrough but the one-line change has a complete recipe"


@pytest.mark.parametrize("number", sorted(SECTIONS))
def test_every_command_of_a_walkthrough_is_one_the_tool_has(number):
    for command in commands(SECTIONS[number]):
        parser().parse_args(command)
    assert number == "2" or [command[0] for command in commands(SECTIONS[number])][-1] == "train"


@pytest.mark.parametrize("number", [number for number in sorted(SECTIONS) if number not in "26"])
def test_a_walkthrough_converts_what_it_trains_on_and_names_it_in_the_recipe(number):
    """One conversion for the training data and one for the held-out set of each manifest the recipe pins, and the
    train command is given a folder for each, in pairs."""
    (recipe,) = recipes(SECTIONS[number])
    typed = [parser().parse_args(command) for command in commands(SECTIONS[number])]
    converted = [arguments.out for arguments in typed if arguments.command == "convert"]
    (train,) = [arguments for arguments in typed if arguments.command == "train"]
    assert len(train.data) == len(train.eval) == len(recipe.manifest_ids)
    assert sorted(converted) == sorted(train.data + train.eval)
    described = [arguments for arguments in typed if arguments.command == "describe"]
    assert len(described) == 1
    if recipe.mode == "base":
        assert train.checkpoint == [f"{recipe.init['checkpoint']}={described[0].path}"] and described[0].name == recipe.init["checkpoint"]
    else:
        assert train.tokenizer == described[0].path and not train.checkpoint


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
    assert 'ENTRYPOINT ["llmframework"]' in dockerfile and "WORKDIR /work" in dockerfile and "gcc" in dockerfile
    for script in re.findall(r"llmframework (/opt/llmframework/\S+)", README):
        assert (ROOT / script.removeprefix("/opt/llmframework/")).is_file(), script
        assert "COPY scripts /opt/llmframework/scripts" in dockerfile
    for text in (README, WALKTHROUGHS):
        for line in re.findall(r"^docker run .*$", text, re.MULTILINE):
            assert " llmframework " in line + " ", line
