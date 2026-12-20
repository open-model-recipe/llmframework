"""The reference backend: plain ``transformers`` + PEFT, small enough to train on a CPU.

Spec: ``docs/SPEC.md`` §12.1.

It exists so that the whole pipeline can be exercised end to end, in CI, on a tiny model,
and as the simplest correct example of the backend contract. It is not built for speed:
one device, float32, no data workers.

What it runs: ``pretrain`` and ``sft`` stages on dense models; from a blueprint (a
Llama-style decoder with random weights) or from a checkpoint directory; full training
or LoRA. It does not do QLoRA, MoE, transforms, or more than one device, and says so
through ``capabilities()``.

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
from llmframework.errors import PreflightError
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
}
DEFAULT_LEARNING_RATE = {"full": 3.0e-4, "lora": 2.0e-4}
DECAYS = ("cosine", "linear", "constant")
# Blueprint ``params`` this backend understands.
BLUEPRINT_PARAMS: Mapping[str, Any] = {"mlp_ratio": 4.0, "tie_word_embeddings": False}

# Config fields that say how a model was saved, not what it is.
_VOLATILE_CONFIG = frozenset({"_name_or_path", "transformers_version", "dtype", "torch_dtype"})
_MOE_CONFIG = frozenset({"num_local_experts", "num_experts", "num_experts_per_tok", "moe_num_experts", "n_experts"})
_COMMIT = re.compile(r"[0-9a-f]{40}")
_FRONT_MATTER_LICENSE = re.compile(r"^license:[ \t]*[\"']?([^\s\"']+)", re.MULTILINE)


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
    """The licence a checkpoint directory declares in its model card, or ``UNKNOWN``."""
    card = directory / "README.md"
    if card.is_file():
        text = card.read_text(encoding="utf-8", errors="replace")
        if text.startswith("---"):
            front = text[3:].split("\n---", 1)[0]
            found = _FRONT_MATTER_LICENSE.search(front)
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
        family="moe" if _MOE_CONFIG & config.keys() else "dense",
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


def _load(transformers, path: str | Path):
    """Load a model from a directory, running only the code that is installed here.

    By default ``transformers`` swaps some layers of a loaded model for compiled
    "kernels" that it fetches from the Hugging Face Hub when the model runs on a GPU.
    That is a download nobody asked for, of code no recipe pins, so it is switched off.
    """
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
        self._tokenizer = None if tokenizer is None else Path(tokenizer)
        self._checkpoints = {ref: Path(path) for ref, path in (checkpoints or {}).items()}
        self._hub, self._device = hub, device
        self._resolved: dict[tuple[str, str], tuple[Path, CheckpointInfo]] = {}

    # ------------------------------------------------------------------ describing

    def capabilities(self) -> frozenset[str]:
        return frozenset({"base", "scratch", "dense", "full", "lora", "pretrain", "sft"})

    def versions(self) -> Mapping[str, str]:
        found = {}
        for package in ("torch", "transformers", "peft", "tokenizers"):
            try:
                found[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                found[package] = "not installed"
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
            model = {
                "source": "blueprint",
                "architecture": "llama",
                "config": {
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
        if checkpoint is not None and not lora:
            return _load(transformers, str(checkpoint))
        start_dir = self._start_dir(recipe, origin)
        if start_dir is None:
            torch.manual_seed(settings["seed"])  # the initial weights are part of the recipe (P10)
            model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**settings["model"]["config"]))
        else:
            model = _load(transformers, str(start_dir))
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
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        return torch.optim.AdamW(trainable, lr=settings["learning_rate"], weight_decay=settings["weight_decay"]), trainable

    def _step(self, torch, model, optimizer, trainable, batch, settings: Mapping[str, Any]) -> float:
        loss = model(**batch).loss
        value = float(loss.detach())
        if math.isfinite(value):  # a non-finite loss is reported, never applied
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if settings["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(trainable, settings["grad_clip"])
            optimizer.step()
        return value

    # ------------------------------------------------------------------ training

    def train(self, recipe: Recipe, stage: Mapping[str, Any], data: Batches, start: TrainState, *,
              out_dir: Path, total_steps: int, checkpoint_every: int,
              origin: Path | None = None) -> Iterator[Event]:  # fmt: skip
        torch, _, _ = _libraries()
        settings = self._settings(recipe, stage, origin)
        encoder = _Encoder(self._tokenizer_path(recipe))
        device = self._torch_device(torch)
        model = self._model(recipe, settings, start.checkpoint, trainable=True, origin=origin).to(device)
        # What this stage's checkpoints are built on, written into each of them for export.
        base = None
        if origin is not None:
            base = {"id": "previous stage", "revision": settings["model"]["sha256"][:40], "path": str(origin)}
        elif recipe.mode == "base":
            directory, info = self._resolve(recipe.init["checkpoint"], recipe.init["revision"])
            base = {"id": info.id, "revision": info.revision, "path": str(directory)}
        model.train()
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
            loss = self._step(torch, model, optimizer, trainable, batch, settings)
            yield Event(step, "loss", {"loss": loss, "tokens": tokens, "learning_rate": rate})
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
        optimizer, trainable = self._optimizer(torch, model, settings)
        on_gpu = device.type == "cuda"
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(device)
        seconds, tokens = 0.0, 0
        for step in range(steps):
            batch, count, _ = self._collate(torch, device, encoder, data.records(step), settings["max_seq_len"])
            began = time.perf_counter()
            self._step(torch, model, optimizer, trainable, batch, settings)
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
        """``eval_loss``: mean negative log-likelihood per predicted token, in nats."""
        torch, _, _ = _libraries()
        settings = self._settings(recipe, stage, origin)
        encoder = _Encoder(self._tokenizer_path(recipe))
        device = self._torch_device(torch)
        model = self._model(recipe, settings, checkpoint, trainable=False, origin=origin).to(device)
        model.eval()
        total, predicted, pending = 0.0, 0, []

        def flush() -> None:
            nonlocal total, predicted
            batch, _, targets = self._collate(torch, device, encoder, pending, settings["max_seq_len"])
            if targets:
                with torch.no_grad():
                    total += float(model(**batch).loss) * targets
                predicted += targets
            pending.clear()

        for record in records:
            pending.append(record)
            if len(pending) == EVAL_BATCH:
                flush()
        if pending:
            flush()
        return {"eval_loss": total / predicted if predicted else math.nan, "eval_tokens": float(predicted)}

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
