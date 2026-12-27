"""The reference backend: plain ``transformers`` + PEFT, small enough to train on a CPU.

Spec: ``docs/SPEC.md`` §12.1.

It exists so that the whole pipeline can be exercised end to end, in CI, on a tiny model,
and as the simplest correct example of the backend contract. It is not built for speed:
one device, float32, no data workers.

What it runs: ``pretrain`` and ``sft`` stages on dense and mixture-of-experts models;
from a blueprint (a Llama-style decoder with random weights, or a Mixtral-style one for
``family: moe``) or from a checkpoint directory; full training or LoRA. For a
mixture-of-experts model it reports how the router spread tokens over the experts at
every step. It converts a dense Llama or Mistral checkpoint into a mixture of experts
(``moe_upcycle``) and checks the result against the dense model before training it. It
does not do QLoRA, the other transforms, or more than one device, and says so through
``capabilities()``.

Training libraries are imported only when a model is actually built, so describing a
tokenizer or a checkpoint needs none of them.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from llmframework.backends.base import (
    COMMON_PARAMS,
    Batches,
    Event,
    ProbeResult,
    TrainState,
    stage_method,
    tree_sha256,
)
from llmframework.devices import device_problem
from llmframework.errors import BackendError, PreflightError
from llmframework.guardrails import router_entropy
from llmframework.ingest import record_kind
from llmframework.licenses import canonical_license
from llmframework.manifest import canonical_json, sha256_bytes, sha256_file
from llmframework.recipe import CheckpointInfo, Recipe, TokenizerInfo

NAME = "reference"
META_NAME = "llmframework.json"
EVAL_BATCH = 8

# Stage ``params`` this backend understands, with defaults. None: taken from
# ``init.schedule`` when the recipe has one, else from the fallbacks below.
STAGE_PARAMS: Mapping[str, Any] = {
    "learning_rate": None,
    "warmup_steps": None,
    "decay": None,  # cosine | linear | constant
    "weight_decay": 0.0,
    "grad_clip": 1.0,  # 0 disables clipping
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_targets": ("q_proj", "v_proj"),
    # A MatMul-free model only: auto | llmframework | mmfreelm (``matmulfree.kernels``).
    "matmulfree_kernels": "auto",
    # all | experts. ``experts``, for a model with ternary experts only: the routers and
    # experts are trained and everything the dense model had is frozen (X4).
    "trainable": "all",
    # off | bf16. ``bf16``: the forward pass of a training step computes in 16 bits where
    # that is safe, which halves the memory of what it holds for the backward pass. The
    # weights, their gradients and the optimizer's state are not changed by it.
    "autocast": "off",
}
DEFAULT_LEARNING_RATE = {"full": 3.0e-4, "lora": 2.0e-4}
DECAYS = ("cosine", "linear", "constant")
# Blueprint ``params`` this backend understands.
BLUEPRINT_PARAMS: Mapping[str, Any] = {"mlp_ratio": 4.0, "tie_word_embeddings": False}
# ``blueprint.moe.params``: the weight of the loss term that keeps expert load balanced.
MOE_PARAMS: Mapping[str, Any] = {"router_aux_loss_coef": 0.001}
# What a ``moe_upcycle`` transform may say, besides its kind and acknowledgement.
UPCYCLE_FIELDS = frozenset({"kind", "acknowledge", "experts", "top_k", "router_aux_loss_coef"})
# Dense architectures whose layers a Mixtral model shares, so their weights carry over.
UPCYCLE_FROM = ("llama", "mistral")
# Dense settings that say nothing about a Mixtral model, or name the model's own type.
_NOT_CARRIED = frozenset({"model_type", "architectures", "pretraining_tp", "attention_bias", "mlp_bias",
                          "_name_or_path", "transformers_version", "dtype", "torch_dtype"})  # fmt: skip
# How far the converted model's outputs may be from the dense model's, relative to their size.
UPCYCLE_TOLERANCE = 1.0e-4

# Config fields that say how a model was saved, not what it is.
_VOLATILE_CONFIG = frozenset({"_name_or_path", "transformers_version", "dtype", "torch_dtype"})
_MOE_CONFIG = frozenset({"num_local_experts", "num_experts", "num_experts_per_tok", "moe_num_experts", "n_experts"})
# The ``model_type`` of a MatMul-free model (``backends/matmulfree.py``, which needs PyTorch to import).
_MATMULFREE_TYPE = "hgrn_bit"
_TERNARY_EXPERTS_TYPE = "ternary_experts"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_FRONT_MATTER_LICENSE = re.compile(r"^license:[ \t]*[\"']?([^\s\"']+)", re.MULTILINE)
_FRONT_MATTER_LICENSE_NAME = re.compile(r"^license_name:[ \t]*[\"']?([^\s\"']+)", re.MULTILINE)


def _tokenizer_file(path: Path) -> Path:
    path = Path(path)
    file = path / "tokenizer.json" if path.is_dir() else path
    if not file.is_file():
        raise PreflightError(f"no tokenizer.json at {path}", codes=["tokenizer_not_found"])
    return file


def describe_tokenizer_file(path: Path) -> TokenizerInfo:
    """A tokenizer is identified by the SHA-256 of its ``tokenizer.json``."""
    from tokenizers import Tokenizer

    file = _tokenizer_file(path)
    return TokenizerInfo(sha256_file(file), Tokenizer.from_file(str(file)).get_vocab_size(with_added_tokens=True))


def _declared_license(directory: Path) -> str:
    """The licence a checkpoint directory declares in its model card, or ``UNKNOWN``.

    A card whose licence is not one of the Hub's own says ``license: other`` and names it
    in ``license_name``: that is ``LicenseRef-<name>`` here (M7)."""
    card = directory / "README.md"
    if card.is_file():
        text = card.read_text(encoding="utf-8", errors="replace")
        if text.startswith("---"):
            front = text[3:].split("\n---", 1)[0]
            found = _FRONT_MATTER_LICENSE.search(front)
            if found and found.group(1).lower() == "other":
                named = _FRONT_MATTER_LICENSE_NAME.search(front)
                if named:
                    return "LicenseRef-" + re.sub(r"[^A-Za-z0-9.-]+", "-", named.group(1)).strip("-")
            if found:
                return found.group(1)
    return "UNKNOWN"


def describe_directory(directory: Path, ref: str, revision: str | None = None) -> CheckpointInfo:
    """Describe a checkpoint directory in the ``transformers`` layout from its files alone.

    The revision of a directory that is not a Hub snapshot is the first 40 hex characters
    of its content hash, so any change to any file is a different revision (P2, P5).
    """
    directory = Path(directory)
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PreflightError(f"{directory} has no readable config.json", codes=["checkpoint_not_found"]) from error
    stable = {key: value for key, value in config.items() if key not in _VOLATILE_CONFIG}
    positions = config.get("max_position_embeddings") or config.get("n_positions") or config.get("n_ctx") or 0
    tokenizer = describe_tokenizer_file(directory)
    return CheckpointInfo(
        id=ref,
        revision=revision or tree_sha256(directory)[:40],
        tokenizer_sha256=tokenizer.sha256,
        vocab_size=int(config.get("vocab_size") or 0),
        family="matmulfree" if config.get("model_type") == _MATMULFREE_TYPE else "moe" if _MOE_CONFIG & config.keys() else "dense",
        architecture_sha256=sha256_bytes(canonical_json(stable).encode("utf-8")),
        license=_declared_license(directory),
        max_positions=int(positions),
    )


def learning_rate(step: int, total_steps: int, *, peak: float, warmup: int, decay: str, scale: float = 1.0) -> float:
    """The learning rate at ``step``: a pure function, so resuming needs no scheduler state."""
    if step < warmup:
        factor = (step + 1) / warmup
    else:
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        factor = {"constant": 1.0, "linear": 1.0 - progress, "cosine": 0.5 * (1.0 + math.cos(math.pi * progress))}[decay]
    return scale * peak * factor


def _libraries():
    """torch, transformers and peft, or a ``PreflightError`` saying what to install."""
    os.environ["USE_HUB_KERNELS"] = "NO"  # see ``_load``: no code is fetched at run time
    try:
        import peft
        import torch
        import transformers
    except ImportError as error:
        raise PreflightError(
            f'the reference backend needs PyTorch, transformers and PEFT ({error}); '
            f'install them with: pip install "llmframework[reference]"',
            codes=["backend_unavailable"],
        ) from error
    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    return torch, transformers, peft


def _routing(model) -> tuple[int, int] | None:
    """(experts, experts used per token) of a mixture-of-experts model; None for a dense one."""
    config = model.config
    experts = getattr(config, "num_local_experts", None) or getattr(config, "num_experts", None)
    if not experts or not hasattr(config, "output_router_logits"):
        return None
    return int(experts), int(getattr(config, "num_experts_per_tok", None) or 1)


def _expert_counts(torch, router_logits, mask, routing: tuple[int, int]):
    """Per layer, how many tokens each expert was given: a (layers, experts) tensor.
    Padding is not counted. The router's logits are one row per token position."""
    experts, top_k = routing
    real = mask.reshape(-1).bool()
    counts = []
    for logits in router_logits:
        chosen = logits.detach()[real.to(logits.device)].topk(top_k, dim=-1).indices.reshape(-1)
        counts.append(torch.bincount(chosen, minlength=experts)[:experts])
    return torch.stack(counts).to("cpu", torch.float64)


def _least_balanced(counts) -> list[float]:
    """The expert load of the layer whose router is least balanced: one collapsed layer is
    a collapse, however even the others are."""
    return min((row.tolist() for row in counts), key=router_entropy)


def upcycle_problem(config: Mapping[str, Any]) -> str | None:
    """Why a checkpoint with this ``config.json`` cannot be converted, or None if it can."""
    kind = config.get("model_type")
    if kind not in UPCYCLE_FROM:
        return (f"moe_upcycle converts {' and '.join(UPCYCLE_FROM)} models; "
                f"there is no mixture-of-experts counterpart of a {kind} model to convert to")  # fmt: skip
    for key in ("attention_bias", "mlp_bias"):
        if config.get(key):
            return f"the checkpoint has {key}, which the converted model has no place for"
    return None


def upcycle(torch, transformers, dense, *, experts: int, top_k: int, router_aux_loss_coef: float, seed: int):
    """A Mixtral-style model that computes what ``dense`` computes (sparse upcycling).

    Every layer's MLP becomes ``experts`` copies of itself and a new router sends each
    token to ``top_k`` of them. The router's weights for a token sum to one and the experts
    start identical, so the outputs are the dense model's until training tells the
    experts apart. The router is new: its weights come from ``seed`` (P10).
    """
    carried = {key: value for key, value in dense.config.to_dict().items() if key not in _NOT_CARRIED}
    config = transformers.MixtralConfig(**{**carried, "num_local_experts": experts, "num_experts_per_tok": top_k,
                                           "router_aux_loss_coef": router_aux_loss_coef})  # fmt: skip
    torch.manual_seed(seed)
    model = transformers.MixtralForCausalLM(config)
    old, new, used = dense.state_dict(), {}, set()

    def take(name: str):
        if name not in old:
            raise BackendError(f"moe_upcycle: the dense model has no {name}", codes=["upcycle_failed"])
        used.add(name)
        return old[name]

    for key, target in model.state_dict().items():
        layer = key.rsplit(".mlp.", 1)[0] + ".mlp."
        if key in old and old[key].shape == target.shape:
            value = take(key)
        elif key.endswith(".mlp.gate.weight"):
            value = target  # the router: there is nothing in a dense model to start it from
        elif key.endswith(".mlp.experts.gate_up_proj"):
            both = torch.cat([take(layer + "gate_proj.weight"), take(layer + "up_proj.weight")])
            value = both.unsqueeze(0).expand(experts, -1, -1)
        elif key.endswith(".mlp.experts.down_proj"):
            value = take(layer + "down_proj.weight").unsqueeze(0).expand(experts, -1, -1)
        else:
            raise BackendError(f"moe_upcycle: this version of transformers lays a Mixtral model out in a way "
                               f"this backend does not know ({key})", codes=["upcycle_failed"])  # fmt: skip
        if value.shape != target.shape:
            raise BackendError(f"moe_upcycle: {key} is {tuple(target.shape)}, the dense weights give "
                               f"{tuple(value.shape)}", codes=["upcycle_failed"])  # fmt: skip
        new[key] = value.clone()
    unused = sorted(old.keys() - used)
    if unused:
        raise BackendError(f"moe_upcycle: weights of the dense model have no place in the converted one: "
                           f"{', '.join(unused[:4])}", codes=["upcycle_failed"])  # fmt: skip
    model.load_state_dict(new)
    return model


def _sample_logits(torch, model, seed: int):
    """What ``model`` predicts for a few random tokens drawn from ``seed``."""
    generator = torch.Generator().manual_seed(seed)
    config = model.config
    width = max(2, min(16, int(getattr(config, "max_position_embeddings", 16) or 16)))
    ids = torch.randint(0, int(config.vocab_size), (2, width), generator=generator)
    was = model.training
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=ids).logits.double()
    model.train(was)
    return logits


def _relative_difference(expected, found) -> float:
    return float((expected - found).abs().max() / expected.abs().max().clamp_min(1.0e-12))


def upcycle_difference(torch, dense, model, seed: int) -> float:
    """The largest difference between the two models' outputs on the same tokens, relative
    to the size of the dense model's outputs. The tokens are random, from ``seed``."""
    return _relative_difference(_sample_logits(torch, dense, seed), _sample_logits(torch, model, seed))


def _load(transformers, path: str | Path, kernels: str | None = None):
    """Load a model from a directory, running only the code that is installed here.

    By default ``transformers`` swaps some layers of a loaded model for compiled
    "kernels" that it fetches from the Hugging Face Hub when the model runs on a GPU.
    That is a download nobody asked for, of code no recipe pins, so it is switched off.

    A MatMul-free model is not one ``transformers`` knows: it is loaded by the
    implementation ``kernels`` names (default: this project's own). Nor is a model
    with ternary experts, which this project's code loads.
    """
    from llmframework.backends import matmulfree, ternary_experts

    if matmulfree.is_matmulfree(path):
        return matmulfree.load_model(path, kernels or matmulfree.OWN)
    if ternary_experts.is_ternary_experts(path):
        return ternary_experts.load_model(path)
    return transformers.AutoModelForCausalLM.from_pretrained(str(path), use_kernels=False)


class _Encoder:
    """Turns a record into token ids.

    Text is encoded with the tokenizer's own special-token rules. A conversation is
    rendered with the tokenizer's chat template when its directory has one; otherwise as
    plain ``role: content`` lines, which is only right for a model that has never seen a
    chat format. ``chat_format`` says which, and is written to the rendered configuration.
    """

    def __init__(self, file: Path):
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(file))
        self._chat = None
        config = file.parent / "tokenizer_config.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")).get("chat_template"):
            from transformers import AutoTokenizer

            self._chat = AutoTokenizer.from_pretrained(str(file.parent))
        self.chat_format = "template" if self._chat is not None else "plain"

    def ids(self, record: Mapping[str, Any]) -> list[int]:
        if record_kind(record) in ("preference", "feedback"):
            # Training on the prompt alone would silently ignore what the record is for.
            raise PreflightError(
                f"record {record.get('id')} is a {record_kind(record)} record, which the reference backend "
                f"cannot train on: it trains on text and on conversations",
                codes=["unsupported_record"],
            )
        if "messages" in record:
            messages = [{"role": m["role"], "content": m["content"]} for m in record["messages"]]
            if self._chat is not None:
                text = self._chat.apply_chat_template(messages, tokenize=False)
                return self._tokenizer.encode(text, add_special_tokens=False).ids
            return self._tokenizer.encode("".join(f"{m['role']}: {m['content']}\n" for m in messages)).ids
        return self._tokenizer.encode(record["text"]).ids


class ReferenceBackend:
    name = NAME

    def __init__(
        self,
        *,
        tokenizer: Path | None = None,
        checkpoints: Mapping[str, Path] | None = None,
        hub: bool = False,
        device: str = "auto",
    ):
        """``tokenizer``: a ``tokenizer.json`` (or its directory); required for ``scratch``
        recipes, and optional for ``base`` ones, where the checkpoint's own is the default.

        ``checkpoints``: local checkpoint directories by the name recipes use for them.
        A name that is not listed is fetched from the Hugging Face Hub only if ``hub`` is
        true; otherwise it is an error. Nothing is downloaded unless asked for.
        """
        self._tokenizer = None if tokenizer is None else Path(os.path.abspath(tokenizer))
        self._checkpoints = {ref: Path(os.path.abspath(path)) for ref, path in (checkpoints or {}).items()}
        self._hub, self._device = hub, device
        self._resolved: dict[tuple[str, str], tuple[Path, CheckpointInfo]] = {}

    # ------------------------------------------------------------------ describing

    def capabilities(self) -> frozenset[str]:
        return frozenset({"base", "scratch", "dense", "moe", "matmulfree", "moe_upcycle", "ternary_experts", "full", "lora",
                          "pretrain", "sft"})  # fmt: skip

    def versions(self) -> Mapping[str, str]:
        found = {}
        for package in ("torch", "transformers", "peft", "tokenizers"):
            try:
                found[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                found[package] = "not installed"
        try:  # only a MatMul-free model can use it; named when it is there, so a run says what trained it
            found["mmfreelm"] = importlib.metadata.version("mmfreelm")
        except importlib.metadata.PackageNotFoundError:
            pass
        return found

    def _resolve(self, ref: str, revision: str) -> tuple[Path, CheckpointInfo]:
        key = (ref, revision)
        if key not in self._resolved:
            if ref in self._checkpoints:
                directory, resolved = self._checkpoints[ref], None
            elif self._hub:
                from huggingface_hub import snapshot_download

                directory = Path(snapshot_download(repo_id=ref, revision=revision))
                # The Hub cache names a snapshot directory after the commit it holds.
                resolved = directory.name if _COMMIT.fullmatch(directory.name) else None
            else:
                raise PreflightError(
                    f"checkpoint {ref} is not among the local checkpoints given to the reference backend, "
                    f"and downloading from the Hub was not enabled (hub=True)",
                    codes=["checkpoint_not_found"],
                )
            self._resolved[key] = (directory, describe_directory(directory, ref, resolved))
        return self._resolved[key]

    def describe_checkpoint(self, ref: str, revision: str) -> CheckpointInfo:
        return self._resolve(ref, revision)[1]

    def _tokenizer_path(self, recipe: Recipe) -> Path:
        if self._tokenizer is not None:
            return _tokenizer_file(self._tokenizer)
        if recipe.mode == "base":
            return _tokenizer_file(self._resolve(recipe.init["checkpoint"], recipe.init["revision"])[0])
        raise PreflightError("a scratch recipe needs a tokenizer: ReferenceBackend(tokenizer=...)",
                             codes=["tokenizer_not_found"])  # fmt: skip

    def describe_tokenizer(self, recipe: Recipe) -> TokenizerInfo:
        return describe_tokenizer_file(self._tokenizer_path(recipe))

    # ------------------------------------------------------------------ settings

    def _settings(self, recipe: Recipe, stage: Mapping[str, Any], origin: Path | None = None) -> dict[str, Any]:
        """Everything this backend will do for ``stage``, resolved and checked.

        Raises ``PreflightError`` with ``unknown_param``, ``invalid_param`` or
        ``unsupported_stage``: a setting this backend would otherwise silently ignore.
        """
        problems: list[tuple[str, str]] = []
        method = stage_method(recipe, stage)
        params = dict(stage.get("params") or {})
        for key in sorted(params.keys() - STAGE_PARAMS.keys() - COMMON_PARAMS):
            problems.append(("unknown_param", f"params.{key} is not a setting of the reference backend"))
        if recipe.mode == "scratch" and method != "full" and origin is None:
            problems.append(("unsupported_stage", f"a model with random weights cannot be trained with {method}"))
        if stage.get("position_extension"):
            problems.append(("unsupported_stage", "the reference backend cannot extend positions"))

        schedule = recipe.init.get("schedule") or {}
        settings = {key: params.get(key, default) for key, default in STAGE_PARAMS.items()}
        if settings["learning_rate"] is None:
            settings["learning_rate"] = schedule.get("peak_lr", DEFAULT_LEARNING_RATE.get(method, 2.0e-4))
        if settings["warmup_steps"] is None:
            settings["warmup_steps"] = schedule.get("warmup_steps", 0)
        if settings["decay"] is None:
            settings["decay"] = schedule.get("decay", "cosine")
        settings["lora_targets"] = list(settings["lora_targets"] or ())

        def number(key: str, minimum: float, *, whole: bool = False, strict: bool = False) -> None:
            value = settings[key]
            good = isinstance(value, int if whole else (int, float)) and not isinstance(value, bool)
            if not good or not math.isfinite(value) or value < minimum or (strict and value == minimum):
                problems.append(("invalid_param", f"params.{key}: {value!r} is not usable"))

        number("learning_rate", 0.0, strict=True)
        number("warmup_steps", 0, whole=True)
        number("weight_decay", 0.0)
        number("grad_clip", 0.0)
        number("lora_rank", 1, whole=True)
        number("lora_alpha", 0.0, strict=True)
        if settings["decay"] not in DECAYS:
            problems.append(("invalid_param", f"decay must be one of {', '.join(DECAYS)}"))
        if not settings["lora_targets"] or not all(isinstance(name, str) for name in settings["lora_targets"]):
            problems.append(("invalid_param", "params.lora_targets must be a list of module names"))
        wanted_kernels = settings.pop("matmulfree_kernels")
        if wanted_kernels not in ("auto", "llmframework", "mmfreelm"):
            problems.append(("invalid_param", "params.matmulfree_kernels must be auto, llmframework or mmfreelm"))
        autocast = settings.pop("autocast")
        if autocast not in ("off", "bf16"):
            problems.append(("invalid_param", "params.autocast must be off or bf16"))
        elif autocast != "off":
            settings["autocast"] = autocast  # recorded only when it is on: a stage without it renders as it always did
        ternary: Mapping[str, Any] | None = None  # the config of a MatMul-free model, if that is what is trained
        trainable = settings.pop("trainable")
        if trainable not in ("all", "experts"):
            problems.append(("invalid_param", "params.trainable must be all or experts"))
        with_experts = False  # whether the model trained has ternary experts

        model: dict[str, Any]
        if origin is not None:
            model = {"source": "previous_stage", "sha256": tree_sha256(origin)}
        elif recipe.mode == "scratch":
            blueprint = recipe.init["blueprint"]
            extra = dict(blueprint.get("params") or {})
            for key in sorted(extra.keys() - BLUEPRINT_PARAMS.keys()):
                problems.append(("unknown_param", f"blueprint.params.{key} is not a setting of the reference backend"))
            options = {key: extra.get(key, default) for key, default in BLUEPRINT_PARAMS.items()}
            if blueprint["d_model"] % blueprint["n_heads"]:
                problems.append(("invalid_param", "blueprint.d_model must be divisible by blueprint.n_heads"))
            routing: dict[str, Any] = {}
            if blueprint["family"] == "matmulfree":
                # Q1. The MLP's width is their rule: two thirds of the ratio, in steps of 256.
                ternary = {
                    "vocab_size": blueprint["vocab_size"],
                    "hidden_size": blueprint["d_model"],
                    "num_hidden_layers": blueprint["n_layers"],
                    "num_heads": blueprint["n_heads"],
                    "hidden_ratio": options["mlp_ratio"],
                    "intermediate_size": 256 * ((int(blueprint["d_model"] * options["mlp_ratio"] * 2 / 3) + 255) // 256),
                    "max_position_embeddings": blueprint["max_seq_len"],
                    "tie_word_embeddings": bool(options["tie_word_embeddings"]),
                }
            if blueprint["family"] == "moe":
                moe = blueprint["moe"]
                given = dict(moe.get("params") or {})
                for key in sorted(given.keys() - MOE_PARAMS.keys()):
                    problems.append(("unknown_param", f"blueprint.moe.params.{key} is not a setting of the reference backend"))
                coef = given.get("router_aux_loss_coef", MOE_PARAMS["router_aux_loss_coef"])
                if isinstance(coef, bool) or not isinstance(coef, (int, float)) or not math.isfinite(coef) or coef < 0:
                    problems.append(("invalid_param", f"blueprint.moe.params.router_aux_loss_coef: {coef!r} is not usable"))
                # Each expert is a whole MLP of the size given: ``intermediate_size`` is per expert.
                routing = {"num_local_experts": moe["experts"], "num_experts_per_tok": moe["top_k"],
                           "router_aux_loss_coef": coef, "sliding_window": None}  # fmt: skip
            model = {"source": "blueprint", "architecture": _MATMULFREE_TYPE, "config": ternary} if ternary else {
                "source": "blueprint",
                "architecture": "mixtral" if routing else "llama",
                "config": {
                    **routing,
                    "vocab_size": blueprint["vocab_size"],
                    "hidden_size": blueprint["d_model"],
                    "intermediate_size": int(options["mlp_ratio"] * blueprint["d_model"]),
                    "num_hidden_layers": blueprint["n_layers"],
                    "num_attention_heads": blueprint["n_heads"],
                    "num_key_value_heads": blueprint["n_heads"],
                    "max_position_embeddings": blueprint["max_seq_len"],
                    "tie_word_embeddings": bool(options["tie_word_embeddings"]),
                },
            }
        else:
            model = {"source": "checkpoint", "checkpoint": recipe.init["checkpoint"],
                     "revision": recipe.init["revision"]}  # fmt: skip
        start_dir = self._start_dir(recipe, origin) if not problems else None
        if start_dir is not None:
            try:
                config = json.loads((Path(start_dir) / "config.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                config = {}
            # A transform is applied once, to the recipe's checkpoint: a later stage starts
            # from a model that already has it.
            wanted = [t for t in recipe.init.get("transforms") or () if t.get("kind") == "moe_upcycle"]
            if wanted and origin is None:
                transform = wanted[0]
                for key in sorted(transform.keys() - UPCYCLE_FIELDS):
                    problems.append(("unknown_param", f"moe_upcycle.{key} is not a setting of the reference backend"))
                amount, top_k = transform.get("experts"), transform.get("top_k")
                coef = transform.get("router_aux_loss_coef", MOE_PARAMS["router_aux_loss_coef"])
                whole = all(isinstance(value, int) and not isinstance(value, bool) for value in (amount, top_k))
                if not whole or amount < 2 or not 1 <= top_k <= amount:
                    problems.append(("invalid_param", "moe_upcycle needs experts (2 or more) and top_k (1 to experts)"))
                if isinstance(coef, bool) or not isinstance(coef, (int, float)) or not math.isfinite(coef) or coef < 0:
                    problems.append(("invalid_param", f"moe_upcycle.router_aux_loss_coef: {coef!r} is not usable"))
                if method != "full":
                    problems.append(("unsupported_stage",
                                     f"a model that has just been converted has a router that has never been "
                                     f"trained: its first stage needs full training, not {method}"))  # fmt: skip
                trouble = upcycle_problem(config)
                if trouble:
                    problems.append(("unsupported_transform", trouble))
                model["upcycle"] = {"architecture": "mixtral", "experts": amount, "top_k": top_k,
                                    "router_aux_loss_coef": coef, "tolerance": UPCYCLE_TOLERANCE}  # fmt: skip
            adding = [t for t in recipe.init.get("transforms") or () if t.get("kind") == "ternary_experts"]
            if adding and origin is None:  # X1–X3
                _libraries()
                from llmframework.backends import ternary_experts

                transform = adding[0]
                problems.extend(ternary_experts.transform_problems(transform))
                trouble = ternary_experts.config_problem(config)
                if trouble:
                    problems.append(("unsupported_transform", trouble))
                chosen = {key: transform.get(key, default) for key, default in ternary_experts.DEFAULTS.items()}
                model["ternary_experts"] = {"experts": transform.get("experts"), **chosen,
                                            "router_start_batches": ternary_experts.ROUTER_START_BATCHES}
                if "layers" in transform:  # only some layers get experts: recorded only when it is said
                    model["ternary_experts"]["layers"] = transform["layers"]
                    trouble = ternary_experts.layers_problem(transform["layers"], config.get("num_hidden_layers"))
                    if trouble and not any("layers" in said for _, said in problems):
                        problems.append(("invalid_param", "ternary_experts." + trouble))
                if chosen["init"] == "zero":  # the converted model computes what the dense one did
                    model["ternary_experts"]["tolerance"] = UPCYCLE_TOLERANCE
                with_experts = True
            if config.get("model_type") == _TERNARY_EXPERTS_TYPE:
                with_experts = True
                if config.get("routers_started") is False and origin is None:  # X7: upcycled, and not trained yet
                    from llmframework.backends import ternary_experts

                    model["router_start_batches"] = ternary_experts.ROUTER_START_BATCHES
                if config.get("packed"):  # X6
                    problems.append(("unsupported_stage",
                                     "this model is packed for running: its experts are stored as the ternary values "
                                     "they compute with, and cannot be trained. Train the model it was packed from"))  # fmt: skip
            if with_experts:
                model["trainable"] = trainable  # X4
                if method != "full":
                    problems.append(("unsupported_stage",
                                     f"a model with ternary experts is trained with full, not {method}: an adapter "
                                     f"would be laid over the experts' unrounded weights. To train the experts alone, "
                                     f"use full with `trainable: experts` in the stage's params"))  # fmt: skip
            if config.get("model_type") == _MATMULFREE_TYPE:
                ternary = config
            if _MOE_CONFIG & config.keys() and "output_router_logits" not in config:
                # S6: a router that cannot be watched is not trained.
                problems.append(("unsupported_stage",
                                 f"the reference backend cannot observe the router of a {config.get('model_type')} "
                                 f"model, so it cannot watch it for collapse"))  # fmt: skip
        # Whether the model is known here: one loaded from a folder that could be read, or one built from a blueprint.
        known = start_dir is not None or (recipe.mode == "scratch" and origin is None)
        if trainable == "experts" and known and not with_experts:  # X4: never silently ignored
            problems.append(("unsupported_stage",
                             "params.trainable: experts is for a model with ternary experts, and this one has none"))
        if ternary is not None and not problems:
            if method != "full":  # Q2
                problems.append(("unsupported_stage",
                                 f"a MatMul-free model is trained with full, not {method}: its weights are ternary, "
                                 f"and an adapter's would not be once merged into them"))  # fmt: skip
            torch, _, _ = _libraries()
            from llmframework.backends import matmulfree

            trouble = matmulfree.config_problem(ternary)
            if trouble:
                problems.append(("unsupported_stage", trouble))
            try:  # Q4: their GPU kernels where they work, this project's own everywhere else
                model["kernels"], why = matmulfree.kernels(wanted_kernels, self._torch_device(torch))
            except ValueError as error:
                problems.append(("backend_unavailable", str(error)))
            else:
                if why:
                    model["kernels_note"] = f"mmfreelm is not used: {why}"
        if problems:
            codes = list(dict.fromkeys(code for code, _ in problems))
            raise PreflightError(f"stage {stage.get('name')}: " + "; ".join(m for _, m in problems), codes=codes)
        if method != "lora":
            for key in ("lora_rank", "lora_alpha", "lora_targets"):
                del settings[key]
        return {"method": method, "seed": recipe.init.get("seed", 0), "max_seq_len": stage["max_seq_len"],
                "model": model, **settings}  # fmt: skip

    def render(self, recipe: Recipe, stage: Mapping[str, Any], out_dir: Path, *,
               origin: Path | None = None) -> list[Path]:  # fmt: skip
        settings = self._settings(recipe, stage, origin)
        file = self._tokenizer_path(recipe)
        document = {
            "backend": NAME,
            "versions": dict(self.versions()),
            "recipe": recipe.hash,
            "stage": stage["name"],
            "tokenizer_sha256": sha256_file(file),
            "chat_format": _Encoder(file).chat_format,
            "optimizer": "AdamW",
            "precision": "float32",
            "hub_kernels": False,
            **settings,
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stage['name']}.{NAME}.json"
        path.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
        return [path]

    # ------------------------------------------------------------------ models

    def _torch_device(self, torch):
        """The device to train on. A GPU that is asked for and cannot be used is an error
        that says what to change (``device_unusable``); ``auto`` falls back to the CPU."""
        if self._device == "auto":
            usable = torch.cuda.is_available() and device_problem(torch, "cuda") is None
            return torch.device("cuda" if usable else "cpu")
        problem = device_problem(torch, self._device)
        if problem is not None:
            raise PreflightError(problem, codes=["device_unusable"])
        return torch.device(self._device)

    def _start_dir(self, recipe: Recipe, origin: Path | None) -> Path | None:
        """The directory a stage's starting weights are loaded from; None: built from the blueprint."""
        if origin is not None:
            return Path(origin)
        if recipe.mode == "base":
            return self._resolve(recipe.init["checkpoint"], recipe.init["revision"])[0]
        return None

    def _model(self, recipe: Recipe, settings: Mapping[str, Any], checkpoint: str | Path | None, *,
               trainable: bool, origin: Path | None = None):  # fmt: skip
        """The model at ``checkpoint`` (a directory this backend wrote), or at the stage's
        starting point when ``checkpoint`` is None."""
        torch, transformers, peft = _libraries()
        lora = settings["method"] == "lora"
        kernels = settings["model"].get("kernels")
        if checkpoint is not None and not lora:
            return _load(transformers, str(checkpoint), kernels)
        start_dir = self._start_dir(recipe, origin)
        if start_dir is None:
            torch.manual_seed(settings["seed"])  # the initial weights are part of the recipe (P10)
            config = settings["model"]["config"]
            if settings["model"]["architecture"] == _MATMULFREE_TYPE:
                from llmframework.backends import matmulfree

                model = matmulfree.new_model(config, kernels)
            elif settings["model"]["architecture"] == "mixtral":
                model = transformers.MixtralForCausalLM(transformers.MixtralConfig(**config))
            else:
                model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**config))
        else:
            model = _load(transformers, str(start_dir), kernels)
            wanted = settings["model"].get("upcycle")
            if wanted:
                dense, model = model, upcycle(
                    torch, transformers, model, experts=wanted["experts"], top_k=wanted["top_k"],
                    router_aux_loss_coef=wanted["router_aux_loss_coef"], seed=settings["seed"],
                )  # fmt: skip
                difference = upcycle_difference(torch, dense, model, settings["seed"])
                if not difference <= wanted["tolerance"]:  # §3.1: the conversion changes the shape, not the function
                    raise BackendError(
                        f"moe_upcycle: the converted model's outputs differ from the dense model's by "
                        f"{difference:.3g} of their size (allowed: {wanted['tolerance']:g}); it was not trained",
                        codes=["upcycle_mismatch"],
                    )
            adding = settings["model"].get("ternary_experts")
            if adding:
                from llmframework.backends import ternary_experts

                before = _sample_logits(torch, model, settings["seed"]) if "tolerance" in adding else None
                try:
                    model = ternary_experts.add_experts(
                        model, experts=adding["experts"], top_k=adding["top_k"], init=adding["init"],
                        router_aux_loss_coef=adding["router_aux_loss_coef"], seed=settings["seed"],
                        layers=adding.get("layers"),
                    )  # fmt: skip
                except ValueError as error:
                    raise BackendError(f"ternary_experts: the checkpoint cannot be given experts: {error}",
                                       codes=["unsupported_transform"]) from error  # fmt: skip
                if before is not None:  # X2: experts that start at zero change nothing yet
                    difference = _relative_difference(before, _sample_logits(torch, model, settings["seed"]))
                    if not difference <= adding["tolerance"]:
                        raise BackendError(
                            f"ternary_experts: with experts that start at zero the model's outputs still differ "
                            f"from the dense model's by {difference:.3g} of their size (allowed: "
                            f"{adding['tolerance']:g}); it was not trained",
                            codes=["upcycle_mismatch"],
                        )
        if trainable and not lora and start_dir is not None and settings["model"].get("trainable") != "experts":
            # Weights that are trained are held in 32 bits: a released checkpoint is usually
            # stored in 16, where most of a training step is smaller than the next value a
            # weight can take. Widening adds nothing and loses nothing. Weights that stay
            # frozen (everything but the experts, with `trainable: experts`) stay as stored.
            model.float()
        if not lora or (checkpoint is None and not trainable):
            return model
        if checkpoint is not None:
            return peft.PeftModel.from_pretrained(model, str(checkpoint), is_trainable=trainable)
        torch.manual_seed(settings["seed"])
        config = peft.LoraConfig(r=settings["lora_rank"], lora_alpha=settings["lora_alpha"], lora_dropout=0.0,
                                 target_modules=settings["lora_targets"], task_type="CAUSAL_LM")  # fmt: skip
        return peft.get_peft_model(model, config)

    def _collate(self, torch, device, encoder: _Encoder, records: Iterable[Mapping[str, Any]], max_len: int):
        """Pad a batch to its longest row. Rows longer than the stage's context are cut to it."""
        rows = [encoder.ids(record)[:max_len] or [0] for record in records]
        width = max(len(row) for row in rows)
        input_ids = torch.zeros((len(rows), width), dtype=torch.long)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            ids = torch.tensor(row, dtype=torch.long)
            input_ids[index, : len(row)] = ids
            labels[index, : len(row)] = ids
            mask[index, : len(row)] = 1
        batch = {"input_ids": input_ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}
        return batch, sum(len(row) for row in rows), sum(max(len(row) - 1, 0) for row in rows)

    def _optimizer(self, torch, model, settings: Mapping[str, Any]):
        if settings["model"].get("trainable") == "experts":  # X4: what the dense model had is frozen
            from llmframework.backends import ternary_experts

            ternary_experts.train_only_experts(model)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        return torch.optim.AdamW(trainable, lr=settings["learning_rate"], weight_decay=settings["weight_decay"]), trainable

    def _step(self, torch, model, optimizer, trainable, batch, settings: Mapping[str, Any],
              routing: tuple[int, int] | None = None) -> tuple[float, list[float] | None]:  # fmt: skip
        """One optimizer step. Returns the loss and, for a mixture-of-experts model, the
        expert load of its least balanced layer on this batch. With a router the loss is
        the model's own, which includes its load-balancing term."""
        with torch.autocast(batch["input_ids"].device.type, dtype=torch.bfloat16, enabled=settings.get("autocast") == "bf16"):
            if routing is None:
                output, load = model(**batch), None
            else:
                output = model(**batch, output_router_logits=True)
                load = _least_balanced(_expert_counts(torch, output.router_logits, batch["attention_mask"], routing))
        loss = output.loss.float()
        value = float(loss.detach())
        if math.isfinite(value):  # a non-finite loss is reported, never applied
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if settings["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(trainable, settings["grad_clip"])
            optimizer.step()
        return value, load

    # ------------------------------------------------------------------ training

    def train(self, recipe: Recipe, stage: Mapping[str, Any], data: Batches, start: TrainState, *,
              out_dir: Path, total_steps: int, checkpoint_every: int,
              origin: Path | None = None) -> Iterator[Event]:  # fmt: skip
        torch, _, _ = _libraries()
        settings = self._settings(recipe, stage, origin)
        encoder = _Encoder(self._tokenizer_path(recipe))
        device = self._torch_device(torch)
        model = self._model(recipe, settings, start.checkpoint, trainable=True, origin=origin).to(device)
        # X2: routers that are new, added by this stage or by `upcycle` before any training (X7).
        batches = (settings["model"].get("ternary_experts") or settings["model"]).get("router_start_batches")
        if batches and start.checkpoint is None:
            from llmframework.backends import ternary_experts

            ternary_experts.centre_routers(model, (
                self._collate(torch, device, encoder, data.records(step), settings["max_seq_len"])[0]
                for step in range(min(batches, total_steps))
            ))  # fmt: skip
            model.config.routers_started = True
        # What this stage's checkpoints are built on, written into each of them for export.
        base = None
        if origin is not None:
            base = {"id": "previous stage", "revision": settings["model"]["sha256"][:40], "path": str(origin)}
        elif recipe.mode == "base":
            directory, info = self._resolve(recipe.init["checkpoint"], recipe.init["revision"])
            base = {"id": info.id, "revision": info.revision, "path": str(directory)}
        model.train()
        routing = _routing(model)
        optimizer, trainable = self._optimizer(torch, model, settings)
        if start.checkpoint is not None:
            optimizer.load_state_dict(torch.load(Path(start.checkpoint) / "optimizer.pt", weights_only=True))
        saved = None
        for step in range(start.step, total_steps):
            rate = learning_rate(step, total_steps, peak=settings["learning_rate"], warmup=settings["warmup_steps"],
                                 decay=settings["decay"], scale=start.lr_scale)  # fmt: skip
            for group in optimizer.param_groups:
                group["lr"] = rate
            batch, tokens, _ = self._collate(torch, device, encoder, data.records(step), settings["max_seq_len"])
            loss, load = self._step(torch, model, optimizer, trainable, batch, settings, routing)
            measured = {"loss": loss, "tokens": tokens, "learning_rate": rate}
            if load is not None:
                measured["expert_load"] = load  # S4, S6
            yield Event(step, "loss", measured)
            if (step + 1) % checkpoint_every == 0 or step + 1 == total_steps:
                saved = self._save(torch, model, optimizer, recipe, stage, settings, start, step + 1, Path(out_dir), base)
                yield Event(step + 1, "checkpoint", {"path": str(saved)})
        yield Event(total_steps, "done", {"path": str(saved if saved is not None else start.checkpoint)})

    def _save(self, torch, model, optimizer, recipe, stage, settings, start: TrainState, step: int, out_dir: Path,
              base: Mapping[str, str] | None) -> Path:  # fmt: skip
        # A checkpoint written after a rollback gets its own name: nothing recorded is overwritten.
        suffix = "" if start.lr_scale == 1.0 else f"-lr{start.lr_scale:g}"
        path = out_dir / f"step-{step:08d}{suffix}"
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(path))  # the whole model, or only the adapter for LoRA
        torch.save(optimizer.state_dict(), path / "optimizer.pt")
        tokenizer = self._tokenizer_path(recipe)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            if (tokenizer.parent / name).is_file() and name != tokenizer.name:
                shutil.copyfile(tokenizer.parent / name, path / name)
        shutil.copyfile(tokenizer, path / "tokenizer.json")
        meta = {"spec": 1, "backend": NAME, "recipe": recipe.hash, "stage": stage["name"], "step": step,
                "method": settings["method"], "lr_scale": start.lr_scale, "base": base}  # fmt: skip
        (path / META_NAME).write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
        return path

    def probe(self, recipe: Recipe, stage: Mapping[str, Any], data: Batches, steps: int, *,
              origin: Path | None = None) -> ProbeResult:  # fmt: skip
        """Run ``steps`` real training steps from the starting point and keep nothing."""
        torch, _, _ = _libraries()
        settings = self._settings(recipe, stage, origin)
        encoder = _Encoder(self._tokenizer_path(recipe))
        device = self._torch_device(torch)
        model = self._model(recipe, settings, None, trainable=True, origin=origin).to(device)
        model.train()
        routing = _routing(model)
        optimizer, trainable = self._optimizer(torch, model, settings)
        on_gpu = device.type == "cuda"
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(device)
        seconds, tokens = 0.0, 0
        for step in range(steps):
            batch, count, _ = self._collate(torch, device, encoder, data.records(step), settings["max_seq_len"])
            began = time.perf_counter()
            self._step(torch, model, optimizer, trainable, batch, settings, routing)
            if on_gpu:
                torch.cuda.synchronize(device)
            if step or steps == 1:  # the first step pays for one-off set-up
                seconds += time.perf_counter() - began
                tokens += count
        peak = torch.cuda.max_memory_reserved(device) / 2**30 if on_gpu else None
        return ProbeResult(peak_vram_gib=peak, tokens_per_second=tokens / seconds if seconds else 0.0, steps=steps)

    # ------------------------------------------------------------------ evaluation and export

    def evaluate(self, recipe: Recipe, stage: Mapping[str, Any], checkpoint: Path | None,
                 records: Iterable[dict], *, origin: Path | None = None) -> Mapping[str, float]:  # fmt: skip
        """``eval_loss``: mean negative log-likelihood per predicted token, in nats. For a
        mixture-of-experts model also ``router_entropy``: how evenly its least balanced
        layer spread the held-out tokens over its experts (1.0 is perfectly even)."""
        torch, _, _ = _libraries()
        settings = self._settings(recipe, stage, origin)
        encoder = _Encoder(self._tokenizer_path(recipe))
        device = self._torch_device(torch)
        model = self._model(recipe, settings, checkpoint, trainable=False, origin=origin).to(device)
        model.eval()
        routing = _routing(model)
        total, predicted, pending, counts = 0.0, 0, [], None

        def flush() -> None:
            nonlocal total, predicted, counts
            batch, _, targets = self._collate(torch, device, encoder, pending, settings["max_seq_len"])
            with torch.no_grad():
                if routing is None:
                    loss = float(model(**batch).loss) if targets else 0.0
                else:
                    output = model(**batch, output_router_logits=True)
                    seen = _expert_counts(torch, output.router_logits, batch["attention_mask"], routing)
                    counts = seen if counts is None else counts + seen
                    # The model adds its load-balancing term to the loss; what is reported is the language loss.
                    extra = getattr(output, "aux_loss", None)
                    balance = 0.0 if extra is None else float(getattr(model.config, "router_aux_loss_coef", 0.0)) * float(extra)
                    loss = float(output.loss) - balance if targets else 0.0
            total += loss * targets
            predicted += targets
            pending.clear()

        for record in records:
            pending.append(record)
            if len(pending) == EVAL_BATCH:
                flush()
        if pending:
            flush()
        metrics = {"eval_loss": total / predicted if predicted else math.nan, "eval_tokens": float(predicted)}
        if counts is not None:
            metrics["router_entropy"] = min(router_entropy(row.tolist()) for row in counts)
        return metrics

    def export(self, checkpoint: Path, out_dir: Path, *, license: str | None = None) -> CheckpointInfo:
        """Write a self-contained ``transformers`` checkpoint: a LoRA adapter is merged into
        its base. The result has no licence unless one is given: what an output may be
        used for is for its maker to declare, not for a tool to infer."""
        checkpoint, out_dir = Path(checkpoint), Path(out_dir)
        license = None if license is None else canonical_license(license)  # M7
        try:
            meta = json.loads((checkpoint / META_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PreflightError(f"{checkpoint} is not a checkpoint written by the reference backend",
                                 codes=["checkpoint_not_found"]) from error  # fmt: skip
        out_dir.mkdir(parents=True, exist_ok=True)
        if meta["method"] == "lora":
            _, transformers, peft = _libraries()
            base = _load(transformers, meta["base"]["path"])
            peft.PeftModel.from_pretrained(base, str(checkpoint)).merge_and_unload().save_pretrained(str(out_dir))
        else:
            for file in checkpoint.iterdir():
                if file.is_file() and file.name not in ("optimizer.pt", META_NAME, "README.md"):
                    shutil.copyfile(file, out_dir / file.name)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            if (checkpoint / name).is_file():
                shutil.copyfile(checkpoint / name, out_dir / name)
        front = f"---\nlicense: {license}\n---\n\n" if license else ""
        base = meta["base"]
        lines = [
            f"Produced by llmframework ({NAME} backend).",
            "",
            f"- recipe: `{meta['recipe']}`",
            f"- stage: `{meta['stage']}`, step {meta['step']}, method `{meta['method']}`",
            f"- base: `{base['id']}` at `{base['revision']}`" if base else "- base: none (trained from scratch)",
            f"- training checkpoint: `{tree_sha256(checkpoint)}`",
        ]
        (out_dir / "README.md").write_text(front + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return describe_directory(out_dir, out_dir.name)
