"""Write a recipe for the data and the model at hand (``docs/SPEC.md`` §2.1, ``W1``–``W4``).

A recipe has a stage for each kind of data, in a fixed order, and values that are
copied from elsewhere: the manifest id of each dataset, the revision and tokenizer hash
of the checkpoint, the licences of both. ``build`` works all of that out, so that nothing
is copied by hand; the few choices left are its options.

The result is an ordinary recipe. It is checked by ``parse_recipe`` before it is
returned, and can be edited like one written by hand.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from llmframework.ingest import record_kind
from llmframework.errors import ManifestError
from llmframework.licenses import UNKNOWN_LICENSE, canonical_license
from llmframework.manifest import load_manifest
from llmframework.recipe import CheckpointInfo, TokenizerInfo, parse_recipe

# The stage that trains on each kind of record, and where it comes in a recipe: what the
# model knows, then how it answers, then which answers it prefers.
STAGE_OF = {"text": "pretrain", "conversation": "sft", "preference": "dpo", "feedback": "kto"}
ORDER = {"pretrain": 0, "sft": 1, "dpo": 2, "kto": 2}
METHODS = ("lora", "qlora", "full")
DEFAULT_SEQ_LEN = 1024
EPOCHS = {"pretrain": 1, "sft": 3, "dpo": 2, "kto": 2}
LEARNING_RATE = {"pretrain": 1.0e-4, "sft": 2.0e-4, "dpo": 5.0e-5, "kto": 5.0e-5}
EVAL_LOSS = {"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.0}
# A MatMul-free model (Q5). Its weights are rounded to three values, so a step too small
# to move a weight across a rounding point changes nothing: it is trained with a far
# larger learning rate than a transformer. 4e-3 is what its authors used for their
# smallest model (2.5e-3 and 1.5e-3 for the larger two). They did not adapt a trained
# model; a tenth of that is this project's starting point, not theirs.
MATMULFREE_PEAK_LR = 4.0e-3
MATMULFREE_ADAPT_LR = 4.0e-4
# Ternary experts added to a checkpoint (X5). The experts start as copies of trained
# weights, so the step is small: 1e-4 is the rate the MoTE paper is reported to use for
# this stage. It has not been tuned here.
TERNARY_EXPERTS_LR = 1.0e-4


@dataclass(frozen=True)
class DataFolder:
    """A folder written by ``convert``, as a recipe sees it."""

    path: Path
    manifest_id: str
    kind: str  # of its records: "text", "conversation", "preference" or "feedback"
    records: int
    licenses: tuple[str, ...]


def read_data_folder(path: Path) -> DataFolder:
    """What a recipe needs to know of a converted folder. Raises ``ValueError`` when it
    is not one, holds nothing that can be trained on, or mixes kinds of record."""
    path = Path(path)
    if not (path / "manifest.json").is_file():
        raise ValueError(f"{path} was not written by `convert`: it has no manifest.json")
    manifest = load_manifest(path / "manifest.json")
    usable = [shard for shard in manifest.shards if not shard.quarantine and shard.records]
    if not usable:
        raise ValueError(f"{path} holds no records that can be trained on (files given no licence are quarantined)")
    kinds = set()
    for shard in usable:
        with open(path / shard.path, encoding="utf-8") as lines:
            kinds.add(record_kind(json.loads(lines.readline())))
    if len(kinds) > 1:
        raise ValueError(f"{path} holds more than one kind of record ({', '.join(sorted(kinds))}): a stage trains on "
                         f"one kind, so convert each into its own folder")  # fmt: skip
    licenses = sorted({shard.license for shard in usable} - {UNKNOWN_LICENSE})
    return DataFolder(path, manifest.id, kinds.pop(), sum(shard.records for shard in usable), tuple(licenses))


def _names(kinds: Sequence[str], folders: Sequence[DataFolder]) -> list[str]:
    """A stage is named after its kind; where two have the same kind, after its folder too."""
    names: list[str] = []
    for kind, folder in zip(kinds, folders):
        name = kind
        if kinds.count(kind) > 1:
            name = f"{kind}-" + (re.sub(r"[^a-z0-9]+", "-", folder.path.name.lower()).strip("-") or "data")
        candidate, number = name, 1
        while candidate in names:
            number += 1
            candidate = f"{name}-{number}"
        names.append(candidate)
    return names


def build(
    data: Sequence[DataFolder],
    *,
    checkpoint: CheckpointInfo | None = None,
    tokenizer: TokenizerInfo | None = None,
    name: str | None = None,
    method: str = "lora",
    max_seq_len: int | None = None,
    batch_size: int | None = None,
    max_gpu_hours: float = 24,
    moe: int | None = None,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    matmulfree: bool = False,
    ternary_experts: int | None = None,
    expert_layers: list[int] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """The recipe for these datasets, as a document ``parse_recipe`` accepts.

    Exactly one of ``checkpoint`` (adapt it) and ``tokenizer`` (train a new model, whose
    size is ``d_model``, ``n_layers`` and ``n_heads``) is given. ``moe`` is a number of
    experts: a new model is then a mixture of experts, and a checkpoint is converted to
    one. ``matmulfree`` makes a new model a MatMul-free one (ternary weights, no
    attention); a checkpoint that is one is seen to be. Such a model is trained in full
    at every stage, on text and conversations only. ``ternary_experts`` gives every layer of
    a dense checkpoint that many ternary experts beside its own MLP, and every stage then
    trains the experts alone. ``max_seq_len`` is by default 1024,
    or what the checkpoint can read if that is less. Raises ``ValueError`` for options
    that cannot go together, and ``RecipeError`` if the result would not be a valid recipe.
    """
    if (checkpoint is None) == (tokenizer is None):
        raise ValueError("give a checkpoint to adapt, or a tokenizer to train a new model from scratch: one of the two")
    if not data:
        raise ValueError("a recipe needs data: name at least one folder written by `convert`")
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if moe is not None and moe < 2:
        raise ValueError("an MoE model has 2 experts or more")
    if matmulfree and checkpoint is not None:
        raise ValueError("a checkpoint is the kind of model it is: --matmulfree is for a new model, with --tokenizer")
    ternary = matmulfree or (checkpoint is not None and checkpoint.family == "matmulfree")
    if ternary and moe is not None:
        raise ValueError("a MatMul-free model cannot be a mixture of experts")
    refused = sorted({STAGE_OF[folder.kind] for folder in data} & {"dpo", "kto"}) if ternary else []
    if refused:
        raise ValueError(f"a MatMul-free model is trained on text and conversations: a {refused[0]} stage runs on "
                         f"LLaMA-Factory, which cannot load one")  # fmt: skip
    if ternary_experts is not None:
        if checkpoint is None:
            raise ValueError("ternary experts are added to a model that exists: give --checkpoint, not --tokenizer")
        if ternary_experts < 2:
            raise ValueError("a model is given 2 ternary experts or more")
        if expert_layers is not None and (not expert_layers or min(expert_layers) < 0 or len(set(expert_layers)) != len(expert_layers)):
            raise ValueError("the layers given experts are numbered from 0, each named once")
        if moe is not None:
            raise ValueError("--moe and --ternary-experts each turn the checkpoint into a mixture of experts: give one")
        if checkpoint.family != "dense":
            raise ValueError(f"ternary experts are added to a dense model; {checkpoint.id} is {checkpoint.family}")
        refused = sorted({STAGE_OF[folder.kind] for folder in data} & {"dpo", "kto"})
        if refused:
            raise ValueError(f"a model with ternary experts is trained on text and conversations: a {refused[0]} stage "
                             f"runs on LLaMA-Factory, which cannot load one")  # fmt: skip
    if max_seq_len is None:
        max_seq_len = DEFAULT_SEQ_LEN if checkpoint is None else min(DEFAULT_SEQ_LEN, checkpoint.max_positions)
    if max_seq_len < 1:
        raise ValueError("max_seq_len is a number of tokens, 1 or more")
    if checkpoint is not None and max_seq_len > checkpoint.max_positions:
        raise ValueError(f"{checkpoint.id} reads at most {checkpoint.max_positions} tokens: "
                         f"use a max_seq_len of {checkpoint.max_positions} or less")  # fmt: skip
    seen: dict[str, Path] = {}
    for folder in data:
        if folder.manifest_id in seen:
            raise ValueError(f"{folder.path} and {seen[folder.manifest_id]} hold the same data")
        seen[folder.manifest_id] = folder.path

    ordered = sorted(data, key=lambda folder: ORDER[STAGE_OF[folder.kind]])  # stable: folders of a kind keep their order
    kinds = [STAGE_OF[folder.kind] for folder in ordered]
    scratch, converting = checkpoint is None, checkpoint is not None and moe is not None

    if scratch:
        blueprint: dict[str, Any] = {"family": "matmulfree" if ternary else "moe" if moe else "dense"}
        if moe:
            blueprint["moe"] = {"experts": moe, "top_k": 2}
        # A MatMul-free model has no attention, so no heads to count: 1 is what its releases use.
        blueprint.update(vocab_size=tokenizer.vocab_size, d_model=d_model, n_layers=n_layers,
                         n_heads=1 if ternary else n_heads, max_seq_len=max_seq_len)  # fmt: skip
        init: dict[str, Any] = {
            "mode": "scratch",
            "tokenizer_sha256": tokenizer.sha256,
            "seed": 1,
            "schedule": {"warmup_steps": 500, "peak_lr": MATMULFREE_PEAK_LR if ternary else 3.0e-4, "decay": "cosine"},
            "blueprint": blueprint,
        }
    else:
        init = {"mode": "base", "checkpoint": checkpoint.id, "revision": checkpoint.revision,
                "tokenizer_sha256": checkpoint.tokenizer_sha256}  # fmt: skip
        if converting:
            init["seed"] = 1
            init["transforms"] = [{"kind": "moe_upcycle", "experts": moe, "top_k": 2, "acknowledge": "architecture-change"}]
        if ternary_experts:
            init["seed"] = 1
            init["transforms"] = [{"kind": "ternary_experts", "experts": ternary_experts, "top_k": 1, "init": "copy",
                                   **({} if expert_layers is None else {"layers": sorted(expert_layers)}),
                                   "acknowledge": "architecture-change"}]  # fmt: skip

    licenses = sorted({license for folder in ordered for license in folder.licenses})
    own = model_license(checkpoint)
    if own is not None and own not in licenses:
        licenses.append(own)

    stages = []
    for index, (stage_name, kind, folder) in enumerate(zip(_names(kinds, ordered), kinds, ordered)):
        whole = index == 0 and (scratch or converting)  # a new or converted model is first trained in full
        size = batch_size or (16 if whole and scratch else 8 if whole else 4)
        if kind in ("dpo", "kto"):  # two replies are read for each example
            size = max(1, size // 2)
        params: dict[str, Any] = {
            "batch_size": size,
            "epochs": EPOCHS[kind],
            # About four checkpoints an epoch, so that a rollback loses little.
            "checkpoint_every": min(500, max(10, math.ceil(folder.records / size) // 4)),
        }
        if not (whole and scratch):  # a new model's first stage follows the schedule in init
            params["learning_rate"] = (TERNARY_EXPERTS_LR if ternary_experts else MATMULFREE_ADAPT_LR if ternary
                                       else 5.0e-5 if whole else LEARNING_RATE[kind])  # fmt: skip
        if ternary_experts:  # the experts and their routers are trained; what the model had is frozen
            params["trainable"] = "experts"
        stage: dict[str, Any] = {"name": stage_name, "kind": kind,
                                 "method": "full" if whole or ternary or ternary_experts else method,
                                 "max_seq_len": max_seq_len}  # fmt: skip
        if folder.manifest_id != ordered[0].manifest_id:
            stage["data"] = {"manifest": folder.manifest_id}
        stage["params"] = params
        stage["exit_gate"] = [dict(EVAL_LOSS)]
        if kind == "dpo":  # the share of held-out pairs in which the better reply is preferred
            stage["exit_gate"].append({"metric": "eval_accuracy", "higher_is_better": True, "floor": 0.6})
        if (whole and moe) or (index == 0 and ternary_experts):
            stage["exit_gate"].append({"metric": "router_entropy", "higher_is_better": True, "floor": 0.6})
        stages.append(stage)

    abort: dict[str, Any] = {"loss_spike_factor": 3.0, "on_nan": "rollback"}
    if moe or ternary_experts:
        abort["min_router_entropy"] = 0.5  # required for an MoE model
    recipe = {
        "spec": 1,
        "name": name or (re.sub(r"[^A-Za-z0-9._-]+", "-", checkpoint.id.rsplit("/", 1)[-1]) + "-tuned" if checkpoint else "my-model"),
        "init": init,
        "data": {"manifest": ordered[0].manifest_id, "licenses": licenses},
        "budget": {"max_gpu_hours": max_gpu_hours},
        "abort": abort,
        "stages": stages,
    }
    if validate:  # off only to show a recipe whose ids are placeholders
        parse_recipe(recipe)
    return recipe


def model_license(checkpoint: CheckpointInfo | None) -> str | None:
    """The licence a checkpoint states, spelt as recipes spell it; None if it states none."""
    if checkpoint is None or not checkpoint.license or checkpoint.license == UNKNOWN_LICENSE:
        return None
    try:
        return canonical_license(checkpoint.license)
    except ManifestError:
        return None


def ordered_folders(data: Sequence[DataFolder]) -> list[DataFolder]:
    """The folders in the order of the stages ``build`` gives them."""
    return sorted(data, key=lambda folder: ORDER[STAGE_OF[folder.kind]])


# ------------------------------------------------------------------------------ as YAML

_PLAIN = re.compile(r"[A-Za-z][A-Za-z0-9_./-]*")
_HASH = re.compile(r"[0-9a-fA-F]{16,}")  # ids are written in quotes, whatever they begin with
_RESERVED = frozenset({"true", "false", "null", "yes", "no", "on", "off", "y", "n"})
WIDTH = 110


def _scalar(value: Any) -> str:
    if value is True or value is False:
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = repr(value)
        if "e" in text:  # YAML reads 5e-05 as text: it wants a point and a signed exponent
            mantissa, exponent = text.split("e")
            text = f"{mantissa if '.' in mantissa else mantissa + '.0'}e{exponent}"
        return text
    text = str(value)
    plain = _PLAIN.fullmatch(text) and text.lower() not in _RESERVED and not _HASH.fullmatch(text)
    return text if plain else json.dumps(text)


def _is_scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list, tuple))


def _flow(value: Any) -> str | None:
    """On one line, if it holds only plain values (or lists and mappings of them)."""
    if _is_scalar(value):
        return _scalar(value)
    if isinstance(value, dict):
        parts = [(key, _flow(item)) for key, item in value.items()]
        return None if any(part is None for _, part in parts) or any(isinstance(item, dict) for item in value.values()) else (
            "{" + ", ".join(f"{key}: {part}" for key, part in parts) + "}")  # fmt: skip
    parts = [_flow(item) for item in value]
    return None if any(part is None for part in parts) or not all(_is_scalar(item) for item in value) else "[" + ", ".join(parts) + "]"


def _block(value: Mapping[str, Any], indent: int) -> list[str]:
    pad, lines = " " * indent, []
    for key, item in value.items():
        flow = _flow(item)
        if flow is not None and len(pad) + len(key) + 2 + len(flow) <= WIDTH:
            lines.append(f"{pad}{key}: {flow}")
        elif isinstance(item, dict):
            lines += [f"{pad}{key}:"] + _block(item, indent + 2)
        else:
            lines.append(f"{pad}{key}:")
            for element in item:
                flow = _flow(element)
                if flow is not None and len(pad) + 4 + len(flow) <= WIDTH:
                    lines.append(f"{pad}  - {flow}")
                else:
                    inner = _block(element, indent + 4)
                    lines += [f"{pad}  - {inner[0].lstrip()}"] + inner[1:]
    return lines


def to_yaml(recipe: Mapping[str, Any], header: Sequence[str] = ()) -> str:
    """The recipe as a YAML file a person can read and edit: short mappings on a line,
    every id in quotes. ``header`` lines become comments at the top."""
    return "\n".join([f"# {line}".rstrip() for line in header] + _block(recipe, 0)) + "\n"
