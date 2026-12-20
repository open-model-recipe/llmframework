"""LLaMA-Factory as a training engine (SPEC §12.2).

LLaMA-Factory (https://github.com/hiyouga/LlamaFactory, Apache-2.0) is installed with this
project and run as a separate program through its own command line, never imported: a
training run that dies, or is stopped, cannot take the core with it. ``command`` can point
at a LLaMA-Factory installed somewhere else. This module itself needs only ``tokenizers``.

The engine trains; the core still decides (§12):

- **Data order.** Each launch is given a file holding the records of every remaining
  step, in the order the core's loader dictates, and the engine is told not to shuffle.
- **Every step is judged.** The engine logs each step's loss to a file; this backend
  follows that file and reports the steps one at a time. The engine runs ahead of what
  has been reported, so a checkpoint counts only once it has been reported: when the core
  stops a run, the engine is stopped and what it wrote unreported is deleted.
- **Rollback** starts the engine again from the last good checkpoint's weights at the
  lower learning rate, with a fresh optimizer and schedule. **Resume** after a crash uses
  the engine's own exact resume.
- **Preference stages** (``dpo``, ``kto``) are measured against the model the stage
  started from, in training and in evaluation, whatever checkpoint the engine was last
  started on. A ``reward_model`` stage produces a scorer: a model with a value head.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from llmframework.backends.base import COMMON_PARAMS, Batches, Event, ProbeResult, TrainState, stage_method, tree_sha256
from llmframework.backends.reference import _tokenizer_file, describe_directory, describe_tokenizer_file
from llmframework.errors import BackendError, PreflightError
from llmframework.ingest import record_kind, record_text
from llmframework.licenses import canonical_license
from llmframework.manifest import sha256_file
from llmframework.recipe import CheckpointInfo, Recipe, TokenizerInfo

NAME = "llamafactory"
META_NAME = "llmframework.json"
LOG_NAME = "trainer_log.jsonl"  # written by the engine: one JSON object per logged step
OUTPUT_NAME = "llamafactory.log"  # everything the engine printed
POLL_SECONDS = 0.2
EVAL_BATCH = 8

ENGINE_STAGE = {"pretrain": "pt", "sft": "sft", "dpo": "dpo", "kto": "kto", "reward_model": "rm"}
# The kind of record (``ingest.record_kind``) each stage kind trains on.
STAGE_RECORDS = {"pretrain": "text", "sft": "conversation", "dpo": "preference", "kto": "feedback",
                 "reward_model": "preference"}  # fmt: skip
PREFERENCE_LOSSES = ("sigmoid", "hinge", "ipo", "kto_pair", "orpo", "simpo")  # "sigmoid" is DPO itself
VALUE_HEAD = "value_head.safetensors"  # what makes a checkpoint a reward model
DECAYS = ("cosine", "linear", "constant")
PRECISIONS = {"bf16": {"bf16": True}, "fp16": {"fp16": True}, "fp32": {}}
DEFAULT_LEARNING_RATE = {"full": 1.0e-5, "lora": 1.0e-4, "qlora": 1.0e-4}

# Stage ``params`` this backend understands, with defaults. None: taken from
# ``init.schedule`` when the recipe has one, else from the fallbacks above.
STAGE_PARAMS: Mapping[str, Any] = {
    "learning_rate": None,
    "warmup_steps": None,
    "decay": None,  # cosine | linear | constant
    "weight_decay": 0.0,
    "grad_clip": 1.0,  # 0 disables clipping
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "lora_targets": "all",  # "all", or a list of module names
    "quantization_bit": 4,  # qlora only: 4 or 8
    "precision": "bf16",  # bf16 | fp16 | fp32
    "template": None,  # the engine's name for the chat format; None: read from the tokenizer
    "pref_loss": "sigmoid",  # dpo only: one of PREFERENCE_LOSSES
    "pref_beta": 0.1,  # dpo and kto: how strongly the reference model holds the result back
    # Any other LLaMA-Factory setting, passed on as written (e.g. {"use_dora": true}). It
    # may not change a setting this backend controls.
    "extra": None,
}

# Files of a trainer checkpoint that are its training state, not the model.
_TRAINER_STATE = frozenset({"optimizer.pt", "scheduler.pt", "scaler.pt", "trainer_state.json", "training_args.bin",
                            "trainer_log.jsonl", "all_results.json", "train_results.json", "eval_results.json",
                            "training_loss.png", "running_log.txt", OUTPUT_NAME, META_NAME, "README.md"})  # fmt: skip
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")


def conversation(record: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """The record's messages if the engine can train on them, else None.

    The engine takes an optional system message, then user and assistant turns in strict
    alternation, ending with the assistant. It silently drops anything else, which would
    shift every later record to a different step, so such a record is refused instead."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    if not all(isinstance(m, Mapping) and isinstance(m.get("content"), str) for m in messages):
        return None
    roles = [m.get("role") for m in messages]
    turns = roles[1:] if roles[0] == "system" else roles
    if len(turns) < 2 or len(turns) % 2 or any(role != ("user", "assistant")[i % 2] for i, role in enumerate(turns)):
        return None
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def prompt(record: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """The record's messages if they are a prompt the engine can train a preference on:
    an optional system message, then user and assistant turns ending with the user."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    if not all(isinstance(m, Mapping) and isinstance(m.get("content"), str) for m in messages):
        return None
    if messages[-1].get("role") != "user":
        return None
    if len(messages) == 1 or (len(messages) == 2 and messages[0].get("role") == "system"):
        return [{"role": m["role"], "content": m["content"]} for m in messages]
    earlier = conversation({"messages": messages[:-1]})
    return None if earlier is None else earlier + [{"role": "user", "content": messages[-1]["content"]}]


_WANTED = {
    "text": "text",
    "conversation": "a conversation: an optional system message, then user and assistant turns in alternation",
    "preference": "a preference: a prompt ending with the user's turn, with a chosen and a rejected reply",
    "feedback": "feedback: a conversation ending with the assistant's turn, marked wanted or unwanted",
}


def _row(wanted: str, record: Mapping[str, Any]) -> dict[str, Any] | None:
    """``record`` as the engine reads it, or None if it is not the kind of record wanted."""
    if record_kind(record) != wanted:
        return None
    if wanted == "text":
        return {"text": record["text"]} if isinstance(record.get("text"), str) else None
    if wanted == "preference":
        messages = prompt(record)
        if messages is None or not all(isinstance(record.get(key), str) for key in ("chosen", "rejected")):
            return None
        return {"messages": messages,
                "chosen": {"role": "assistant", "content": record["chosen"]},
                "rejected": {"role": "assistant", "content": record["rejected"]}}  # fmt: skip
    messages = conversation(record)
    if messages is None:
        return None
    if wanted == "feedback":
        return {"messages": messages, "label": record["label"]} if isinstance(record.get("label"), bool) else None
    return {"messages": messages}


def dataset_files(kind: str, name: str, records: Iterable[Mapping[str, Any]], directory: Path) -> int:
    """Write ``records`` as the dataset ``name`` in the engine's layout; returns how many.

    Raises ``PreflightError(unsupported_record)`` for a record the stage kind cannot use
    (``STAGE_RECORDS``): the engine would drop it, and every later record would then fall
    in a different step.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    wanted, count = STAGE_RECORDS[kind], 0
    with open(directory / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as out:
        for record in records:
            row = _row(wanted, record)
            if row is None:
                raise PreflightError(
                    f"record {record.get('id', count)} cannot be used by a {kind} stage on LLaMA-Factory, "
                    f"which needs {_WANTED[wanted]}",
                    codes=["unsupported_record"],
                )
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if wanted == "text":
        entry: dict[str, Any] = {"file_name": f"{name}.jsonl", "columns": {"prompt": "text"}}
    else:
        entry = {
            "file_name": f"{name}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"},
        }  # fmt: skip
        if wanted == "preference":
            entry["ranking"] = True
            entry["columns"].update(chosen="chosen", rejected="rejected")
        elif wanted == "feedback":
            entry["columns"]["kto_tag"] = "label"
    info = directory / "dataset_info.json"
    known = json.loads(info.read_text(encoding="utf-8")) if info.is_file() else {}
    known[name] = entry
    info.write_text(json.dumps(known, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    return count


def _write_json(path: Path, document: Mapping[str, Any]) -> Path:
    """Write ``document`` as JSON. The engine's own configuration files are given the
    ``.yaml`` suffix: JSON is YAML, and LLaMA-Factory 0.9.5 fails to read a ``.json`` one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def default_command() -> list[str]:
    """How to start the LLaMA-Factory installed beside this project: with the Python that
    is running now, so it works whether or not the environment's programs are on PATH."""
    if importlib.util.find_spec("llamafactory") is not None:
        return [sys.executable, "-m", "llamafactory.cli"]
    return ["llamafactory-cli"]


def error_text(output: str, limit: int = 3000) -> str:
    """The part of the engine's output that says why it failed: its last traceback, up to
    the line naming the exception. What a program printed normally is often written out
    after the traceback, so the end of the output is not always the error. A long
    traceback keeps both ends: where the engine was, and what finally went wrong."""
    start = output.rfind("Traceback (most recent call last)")
    if start < 0:
        return output.strip()[-limit:]
    lines = output[start:].splitlines()
    block = lines[:1]
    for line in lines[1:]:
        block.append(line)
        if line and not line[0].isspace():  # the exception itself ends the traceback
            break
    text = "\n".join(block)
    if len(text) <= limit:
        return text
    return text[: limit // 3] + "\n  [...]\n" + text[-(limit - limit // 3):]


def _stop(process: subprocess.Popen) -> None:
    """Stop the engine and everything it started."""
    if process.poll() is None:
        if os.name == "nt":  # a console script is a launcher with the interpreter as its child
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class LlamaFactoryBackend:
    name = NAME

    def __init__(
        self,
        *,
        checkpoints: Mapping[str, Path] | None = None,
        tokenizer: Path | None = None,
        command: Sequence[str] | None = None,
        gpu: str | None = "0",
        environment: Mapping[str, str] | None = None,
    ):
        """``checkpoints``: local checkpoint directories, in the ``transformers`` layout, by
        the name recipes use for them. Nothing is downloaded: the engine is run offline.

        ``tokenizer``: a ``tokenizer.json`` (or its directory); needed for a ``scratch``
        recipe, whose later stages this backend can run. The default for a ``base`` recipe
        is the checkpoint's own.

        ``command``: how to start LLaMA-Factory. The default is the one installed with
        this project; give the full path of another environment's ``llamafactory-cli`` to
        use that one.

        ``gpu``: the one device the engine may use (``CUDA_VISIBLE_DEVICES``). With several
        visible it would split each step's records between them in its own way. None
        leaves the environment as it is.
        """
        self._checkpoints = {ref: Path(os.path.abspath(path)) for ref, path in (checkpoints or {}).items()}
        self._tokenizer = None if tokenizer is None else Path(os.path.abspath(tokenizer))
        self._command = default_command() if command is None else [str(part) for part in command]
        self._environment = {
            "HF_HUB_OFFLINE": "1",  # only local files: nothing is downloaded
            "HF_DATASETS_OFFLINE": "1",
            "USE_HUB_KERNELS": "NO",  # B11: only installed code runs
            # B11: nothing is compiled at run time. On a GPU, PyTorch hands some operations
            # to kernels it compiles on first use, which fails where there is no C compiler.
            "TORCH_DISABLE_NATIVE_JIT": "1",
            "WANDB_DISABLED": "true",
            "PYTHONUTF8": "1",
            **({} if gpu is None else {"CUDA_VISIBLE_DEVICES": str(gpu)}),
            **dict(environment or {}),
        }
        self._described: dict[str, CheckpointInfo] = {}
        self._versions: dict[str, str] | None = None

    # ------------------------------------------------------------------ describing

    def capabilities(self) -> frozenset[str]:
        return frozenset({"base", "scratch", "dense", "full", "lora", "qlora", *ENGINE_STAGE})

    def versions(self) -> Mapping[str, str]:
        """What the engine reports about itself (``llamafactory-cli env``)."""
        if self._versions is None:
            try:
                done = subprocess.run([*self._command, "env"], capture_output=True, text=True, encoding="utf-8",
                                      errors="replace", env={**os.environ, **self._environment}, check=False)  # fmt: skip
            except OSError as error:
                raise PreflightError(
                    f"LLaMA-Factory could not be started with {' '.join(self._command)!r} ({error}). It is "
                    f"installed with this project (pip install llamafactory puts it back); to use one installed "
                    f"elsewhere, give the path of its llamafactory-cli: LlamaFactoryBackend(command=[...])",
                    codes=["backend_unavailable"],
                ) from error
            if done.returncode:
                raise PreflightError(
                    f"LLaMA-Factory did not start: {(done.stderr or done.stdout).strip()[-600:]}",
                    codes=["backend_unavailable"],
                )
            found = {}
            for line in done.stdout.splitlines():
                key, _, value = line.strip().lstrip("-").strip().partition(":")
                if value.strip() and key.strip().endswith("version"):  # not the folder or git commit it ran in
                    found[key.replace("`", "").strip()] = value.strip()
            self._versions = found or {"llamafactory": "unknown"}
        return dict(self._versions)

    def _directory(self, ref: str) -> Path:
        if ref not in self._checkpoints:
            raise PreflightError(
                f"checkpoint {ref} is not among the local checkpoints given to the LLaMA-Factory backend: "
                f"download it and pass its directory, LlamaFactoryBackend(checkpoints={{{ref!r}: path}})",
                codes=["checkpoint_not_found"],
            )
        return self._checkpoints[ref]

    def describe_checkpoint(self, ref: str, revision: str) -> CheckpointInfo:
        if ref not in self._described:
            self._described[ref] = describe_directory(self._directory(ref), ref)
        return self._described[ref]

    def _tokenizer_path(self, recipe: Recipe) -> Path:
        if self._tokenizer is not None:
            return _tokenizer_file(self._tokenizer)
        if recipe.mode == "base":
            return _tokenizer_file(self._directory(recipe.init["checkpoint"]))
        raise PreflightError("a scratch recipe needs a tokenizer: LlamaFactoryBackend(tokenizer=...)",
                             codes=["tokenizer_not_found"])  # fmt: skip

    def describe_tokenizer(self, recipe: Recipe) -> TokenizerInfo:
        return describe_tokenizer_file(self._tokenizer_path(recipe))

    # ------------------------------------------------------------------ settings

    def _model_dir(self, recipe: Recipe, origin: Path | None) -> Path:
        return Path(origin) if origin is not None else self._directory(recipe.init["checkpoint"])

    def _settings(self, recipe: Recipe, stage: Mapping[str, Any], origin: Path | None = None) -> dict[str, Any]:
        """Everything this backend will do for ``stage``, resolved and checked.

        Raises ``PreflightError`` with ``unknown_param``, ``invalid_param``,
        ``unsupported_stage`` or ``tokenizer_mismatch``.
        """
        problems: list[tuple[str, str]] = []
        method = stage_method(recipe, stage)
        params = dict(stage.get("params") or {})
        for key in sorted(params.keys() - STAGE_PARAMS.keys() - COMMON_PARAMS):
            problems.append(("unknown_param", f"params.{key} is not a setting of the LLaMA-Factory backend; "
                                              f"settings of LLaMA-Factory itself go in params.extra"))  # fmt: skip
        if recipe.mode == "scratch" and origin is None:
            problems.append(("unsupported_stage", "the LLaMA-Factory backend does not build a model from a blueprint: "
                                                  "run the first stage on a backend that does"))  # fmt: skip
        if stage.get("kind") not in ENGINE_STAGE:
            problems.append(("unsupported_stage", f"the LLaMA-Factory backend does not run {stage.get('kind')} stages"))
        if stage.get("position_extension"):
            problems.append(("unsupported_stage", "the LLaMA-Factory backend cannot extend positions"))
        if origin is not None and (Path(origin) / VALUE_HEAD).is_file():
            problems.append(("unsupported_stage", "the stage before this one produced a reward model, which scores "
                                                  "replies and is not a model to go on training"))  # fmt: skip
        kind = stage.get("kind")
        for key, kinds in (("pref_loss", ("dpo",)), ("pref_beta", ("dpo", "kto"))):
            if key in params and kind not in kinds:
                problems.append(("invalid_param", f"params.{key} applies to {' and '.join(kinds)} stages only"))

        schedule = recipe.init.get("schedule") or {}
        settings = {key: params.get(key, default) for key, default in STAGE_PARAMS.items()}
        if settings["learning_rate"] is None:
            settings["learning_rate"] = schedule.get("peak_lr", DEFAULT_LEARNING_RATE.get(method, 1.0e-4))
        if settings["warmup_steps"] is None:
            settings["warmup_steps"] = schedule.get("warmup_steps", 0)
        if settings["decay"] is None:
            settings["decay"] = schedule.get("decay", "cosine")
        settings["extra"] = dict(settings["extra"] or {}) if isinstance(settings["extra"] or {}, Mapping) else None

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
        number("lora_dropout", 0.0)
        number("pref_beta", 0.0, strict=True)
        if settings["pref_loss"] not in PREFERENCE_LOSSES:
            problems.append(("invalid_param", f"params.pref_loss must be one of {', '.join(PREFERENCE_LOSSES)}"))
        if settings["decay"] not in DECAYS:
            problems.append(("invalid_param", f"params.decay must be one of {', '.join(DECAYS)}"))
        if settings["precision"] not in PRECISIONS:
            problems.append(("invalid_param", f"params.precision must be one of {', '.join(PRECISIONS)}"))
        if settings["quantization_bit"] not in (4, 8):
            problems.append(("invalid_param", "params.quantization_bit must be 4 or 8"))
        targets = settings["lora_targets"]
        if isinstance(targets, (list, tuple)) and targets and all(isinstance(name, str) for name in targets):
            settings["lora_targets"] = ",".join(targets)
        elif not isinstance(targets, str) or not targets:
            problems.append(("invalid_param", 'params.lora_targets must be "all" or a list of module names'))
        if settings["template"] is not None and not isinstance(settings["template"], str):
            problems.append(("invalid_param", "params.template must be the name of a LLaMA-Factory template"))
        if settings["extra"] is None:
            problems.append(("invalid_param", "params.extra must be a mapping of LLaMA-Factory settings"))

        model: dict[str, Any] = {}
        if origin is not None:
            model = {"source": "previous_stage", "sha256": tree_sha256(origin)}
        elif recipe.mode == "base":
            model = {"source": "checkpoint", "checkpoint": recipe.init["checkpoint"], "revision": recipe.init["revision"]}
        if not problems:
            # The engine reads the tokenizer from the model's directory, so that must be
            # the tokenizer the recipe was checked against.
            pinned, inside = self._tokenizer_path(recipe), self._model_dir(recipe, origin) / "tokenizer.json"
            if not inside.is_file() or sha256_file(inside) != sha256_file(pinned):
                problems.append(("tokenizer_mismatch", "the model directory does not hold the tokenizer the recipe pins"))
        if problems:
            codes = list(dict.fromkeys(code for code, _ in problems))
            raise PreflightError(f"stage {stage.get('name')}: " + "; ".join(m for _, m in problems), codes=codes)

        if method == "full":
            for key in ("lora_rank", "lora_alpha", "lora_dropout", "lora_targets"):
                del settings[key]
        if method != "qlora":
            del settings["quantization_bit"]
        if kind != "dpo":
            del settings["pref_loss"]
        if kind not in ("dpo", "kto"):
            del settings["pref_beta"]
        resolved = {"kind": stage["kind"], "method": method, "seed": recipe.init.get("seed", 0),
                    "max_seq_len": stage["max_seq_len"], "model": model, **settings}  # fmt: skip
        resolved["engine"] = engine = self._engine_config(resolved)
        clash = sorted(resolved["extra"].keys() & (engine.keys() | _PER_LAUNCH))
        if clash:
            raise PreflightError(
                f"stage {stage.get('name')}: params.extra may not set {', '.join(clash)}: the backend controls "
                f"{'it' if len(clash) == 1 else 'them'}",
                codes=["invalid_param"],
            )
        engine.update(resolved["extra"])
        return resolved

    @staticmethod
    def _engine_config(settings: Mapping[str, Any]) -> dict[str, Any]:
        """The part of LLaMA-Factory's configuration that is the same for every launch."""
        method = settings["method"]
        config: dict[str, Any] = {
            "stage": ENGINE_STAGE[settings["kind"]],
            "finetuning_type": "full" if method == "full" else "lora",
            "cutoff_len": settings["max_seq_len"],
            "packing": False,  # one record per sequence: a step is exactly the records the core chose
            "disable_shuffling": True,  # the core's order, not the engine's
            "overwrite_cache": True,
            "dataloader_num_workers": 0,
            "trust_remote_code": False,
            "report_to": "none",
            "plot_loss": False,
            "seed": settings["seed"],
            "data_seed": settings["seed"],
            "lr_scheduler_type": settings["decay"],
            "warmup_steps": settings["warmup_steps"],
            "weight_decay": settings["weight_decay"],
            "max_grad_norm": settings["grad_clip"],
            "gradient_accumulation_steps": 1,
            **PRECISIONS[settings["precision"]],
        }
        if settings["template"] is not None:
            config["template"] = settings["template"]
        if method != "full":
            config.update(lora_rank=settings["lora_rank"], lora_alpha=settings["lora_alpha"],
                          lora_dropout=settings["lora_dropout"], lora_target=settings["lora_targets"])  # fmt: skip
        if method == "qlora":
            config.update(quantization_bit=settings["quantization_bit"], quantization_method="bnb")
        for key in ("pref_loss", "pref_beta"):
            if key in settings:
                config[key] = settings[key]
        return config

    def render(self, recipe: Recipe, stage: Mapping[str, Any], out_dir: Path, *,
               origin: Path | None = None) -> list[Path]:  # fmt: skip
        settings = self._settings(recipe, stage, origin)
        document = {
            "backend": NAME,
            "versions": dict(self.versions()),
            "recipe": recipe.hash,
            "stage": stage["name"],
            "tokenizer_sha256": sha256_file(self._tokenizer_path(recipe)),
            "data_order": "the core's: one file per launch, in step order, not shuffled by the engine",
            "tokens_counted": "record content, without the chat format's own tokens",
            "set_per_launch": sorted(_PER_LAUNCH),
            "environment": dict(self._environment),
            **{key: value for key, value in settings.items() if key != "extra"},
        }
        return [_write_json(Path(out_dir) / f"{stage['name']}.{NAME}.json", document)]

    # ------------------------------------------------------------------ running the engine

    def _weights(self, settings: Mapping[str, Any], model_dir: Path, checkpoint: str | Path | None) -> dict[str, Any]:
        """Which model the engine loads: the stage's starting point, or one of its checkpoints."""
        if checkpoint is None:
            return {"model_name_or_path": str(model_dir)}
        if settings["method"] == "full":
            return {"model_name_or_path": str(checkpoint)}
        return {"model_name_or_path": str(model_dir), "adapter_name_or_path": str(checkpoint),
                "create_new_adapter": False}  # fmt: skip

    @staticmethod
    def _reference(settings: Mapping[str, Any], model_dir: Path, *, training: bool) -> dict[str, Any]:
        """The model a preference stage is measured against: the one the stage started from.

        Left to itself the engine takes whatever it was last started on, which after a
        rollback of a fully trained model is a checkpoint, and in an evaluation is the
        model being evaluated, so that every evaluation gives the same loss. With an
        adapter, training already uses the model without its adapter, which is the start.
        """
        if settings["kind"] not in ("dpo", "kto") or (training and settings["method"] != "full"):
            return {}
        reference: dict[str, Any] = {"ref_model": str(model_dir)}
        if settings["method"] == "qlora":
            reference["ref_model_quantization_bit"] = settings["quantization_bit"]
        return reference

    def _spawn(self, action: str, config: Path, output: Path) -> subprocess.Popen:
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        self.versions()  # refuses, with advice, when the engine cannot be started at all
        with open(output, "ab") as sink:
            return subprocess.Popen([*self._command, action, str(config)], stdout=sink, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, cwd=str(config.parent),
                                    env={**os.environ, **self._environment}, **group)  # fmt: skip

    @staticmethod
    def _failed(process: subprocess.Popen, output: Path, doing: str) -> BackendError:
        try:
            tail = error_text(output.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            tail = ""
        return BackendError(f"LLaMA-Factory failed while {doing} (exit code {process.returncode}); its output "
                            f"is in {output}:\n{tail}", codes=["engine_failed"])  # fmt: skip

    def _finish(self, action: str, config: Path, output: Path, doing: str) -> None:
        process = self._spawn(action, config, output)
        try:
            process.wait()
        finally:
            _stop(process)
        if process.returncode:
            raise self._failed(process, output, doing)

    @staticmethod
    def _follow(process: subprocess.Popen, log: Path, offset: int = 0) -> Iterator[dict]:
        """The engine's log entries as they are written, until it exits."""
        pending = b""
        while True:
            running = process.poll() is None
            if log.is_file():
                with open(log, "rb") as file:
                    file.seek(offset)
                    chunk = file.read()
                offset += len(chunk)
                *lines, pending = (pending + chunk).split(b"\n")
                for line in lines:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(entry, dict):
                        yield entry
            if not running:
                return
            time.sleep(POLL_SECONDS)

    def _counter(self, recipe: Recipe, limit: int):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self._tokenizer_path(recipe)))

        def count(records: Iterable[Mapping[str, Any]]) -> int:
            total = 0
            for record in records:
                total += min(len(tokenizer.encode(record_text(record)).ids), limit)
            return total

        return count

    def _seal(self, checkpoint: Path, model_dir: Path, meta: Mapping[str, Any]) -> Path:
        """Make a checkpoint the engine wrote one the core can be told about: usable on its
        own (with its tokenizer), and saying where it came from."""
        for name in _TOKENIZER_FILES:
            if (model_dir / name).is_file() and not (checkpoint / name).is_file():
                shutil.copyfile(model_dir / name, checkpoint / name)
        if not (checkpoint / META_NAME).is_file():
            _write_json(checkpoint / META_NAME, meta)
        return checkpoint

    @staticmethod
    def _meta(checkpoint: str | Path) -> dict[str, Any]:
        try:
            meta = json.loads((Path(checkpoint) / META_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PreflightError(f"{checkpoint} is not a checkpoint written by the LLaMA-Factory backend",
                                 codes=["checkpoint_not_found"]) from error  # fmt: skip
        if meta.get("backend") != NAME:
            raise PreflightError(f"{checkpoint} was written by the {meta.get('backend')} backend",
                                 codes=["checkpoint_not_found"])  # fmt: skip
        return meta

    def train(self, recipe: Recipe, stage: Mapping[str, Any], data: Batches, start: TrainState, *,
              out_dir: Path, total_steps: int, checkpoint_every: int,
              origin: Path | None = None) -> Iterator[Event]:  # fmt: skip
        settings = self._settings(recipe, stage, origin)
        if start.step >= total_steps:
            yield Event(total_steps, "done", {"path": str(start.checkpoint)})
            return
        model_dir, out_dir = self._model_dir(recipe, origin), Path(out_dir)
        count_tokens = self._counter(recipe, settings["max_seq_len"])

        # A segment is one run of the engine's trainer: a starting step, a learning-rate
        # scale and the weights it began from. A crash is resumed inside its segment; a
        # rollback opens a new one.
        previous = self._meta(start.checkpoint) if start.checkpoint is not None else None
        if previous is not None and previous["lr_scale"] == start.lr_scale and previous["trainer_state"]:
            segment, first, began_from = Path(start.checkpoint).parent, previous["segment_start"], previous["began_from"]
            resume: str | None = str(start.checkpoint)
        else:
            segment, first, began_from = out_dir / f"segment-{start.step:08d}-lr{start.lr_scale:g}", start.step, start.checkpoint
            resume = None
            shutil.rmtree(segment, ignore_errors=True)  # an attempt that never reached a recorded checkpoint
        segment.mkdir(parents=True, exist_ok=True)
        steps = total_steps - first
        dataset_files(stage["kind"], "train",
                      (record for step in range(first, total_steps) for record in data.records(step)),
                      segment / "data")  # fmt: skip
        launch = {
            **settings["engine"],
            **self._weights(settings, model_dir, began_from),
            **self._reference(settings, model_dir, training=True),
            "do_train": True,
            "dataset_dir": str(segment / "data"),
            "dataset": "train",
            "output_dir": str(segment),
            "overwrite_output_dir": resume is None,
            "resume_from_checkpoint": resume,
            "max_steps": steps,
            "num_train_epochs": 1.0,
            "per_device_train_batch_size": data.loader.batch_size,
            "learning_rate": settings["learning_rate"] * start.lr_scale,
            "logging_steps": 1,
            "save_strategy": "steps",
            "save_steps": checkpoint_every,
            "save_only_model": False,
        }
        config = _write_json(segment / f"launch-{start.step:08d}.yaml", launch)
        base = None
        if origin is not None:
            base = {"id": "previous stage", "revision": settings["model"]["sha256"][:40], "path": str(origin)}
        elif recipe.mode == "base":
            info = self.describe_checkpoint(recipe.init["checkpoint"], recipe.init["revision"])
            base = {"id": info.id, "revision": info.revision, "path": str(model_dir)}

        def sealed(checkpoint: Path, step: int, trainer_state: bool = True) -> str:
            meta = {"spec": 1, "backend": NAME, "recipe": recipe.hash, "stage": stage["name"], "step": step,
                    "kind": stage["kind"], "method": settings["method"], "template": settings["template"],
                    "lr_scale": start.lr_scale,
                    "segment_start": first, "began_from": None if began_from is None else str(began_from),
                    "trainer_state": trainer_state, "base": base}  # fmt: skip
            return str(self._seal(checkpoint, model_dir, meta))

        log, output = segment / LOG_NAME, segment / OUTPUT_NAME
        offset = log.stat().st_size if resume is not None and log.is_file() else 0
        done = start.step - first  # trainer steps already run in this segment
        process = self._spawn("train", config, output)
        try:
            for entry in self._follow(process, log, offset):
                count, loss = entry.get("current_steps"), entry.get("loss")
                if loss is None or not isinstance(count, int) or count <= done:
                    continue
                if count != done + 1:
                    raise BackendError(f"LLaMA-Factory logged step {count} after step {done}: every step must be "
                                       f"logged for the core to judge it", codes=["engine_failed"])  # fmt: skip
                saved = segment / f"checkpoint-{done}"
                if done % checkpoint_every == 0 and first + done > start.step and saved.is_dir():
                    yield Event(first + done, "checkpoint", {"path": sealed(saved, first + done)})
                yield Event(first + done, "loss", {"loss": float(loss), "tokens": count_tokens(data.records(first + done)),
                                                   "learning_rate": entry.get("lr")})  # fmt: skip
                done = count
            if process.returncode:
                raise self._failed(process, output, f"training stage {stage['name']}")
            if done != steps:
                raise BackendError(f"LLaMA-Factory stopped after {done} of {steps} steps; its output is in {output}",
                                   codes=["engine_failed"])  # fmt: skip
            final = segment / f"checkpoint-{steps}"
            if final.is_dir():
                path = sealed(final, total_steps)
            else:  # the trainer wrote the finished model beside its checkpoints, not as one
                final = segment / "final"
                final.mkdir(exist_ok=True)
                for file in segment.iterdir():
                    if file.is_file() and file.name not in _TRAINER_STATE and not file.name.startswith("launch-"):
                        shutil.copyfile(file, final / file.name)
                path = sealed(final, total_steps, trainer_state=False)
            yield Event(total_steps, "checkpoint", {"path": path})
            yield Event(total_steps, "done", {"path": path})
        finally:
            _stop(process)
            for unreported in segment.glob("checkpoint-*"):  # written ahead of what the core accepted
                if not (unreported / META_NAME).is_file():
                    shutil.rmtree(unreported, ignore_errors=True)

    def probe(self, recipe: Recipe, stage: Mapping[str, Any], data: Batches, steps: int, *,
              origin: Path | None = None) -> ProbeResult:  # fmt: skip
        """A few real steps, keeping nothing. The engine does not report its peak memory."""
        with tempfile.TemporaryDirectory(prefix="llmframework-probe-") as work:
            tokens, seen = [], []
            for event in self.train(recipe, stage, data, TrainState(), out_dir=Path(work), total_steps=steps,
                                    checkpoint_every=steps + 1, origin=origin):  # fmt: skip
                if event.kind == "loss":
                    tokens.append(event.data["tokens"])
                    seen.append(time.monotonic())
        elapsed = seen[-1] - seen[0] if len(seen) > 1 else 0.0
        rate = sum(tokens[1:]) / elapsed if elapsed > 0 else 0.0  # the first step includes loading the model
        return ProbeResult(peak_vram_gib=None, tokens_per_second=rate, steps=len(seen))

    def evaluate(self, recipe: Recipe, stage: Mapping[str, Any], checkpoint: Path | None,
                 records: Iterable[dict], *, origin: Path | None = None) -> Mapping[str, float]:  # fmt: skip
        """``eval_loss`` as the engine's trainer computes it: for text and conversations,
        the mean over batches of each batch's loss per predicted token; for a preference
        stage, the stage's own loss against the model it started from, which is the same
        number for every starting point (ln 2 for DPO). ``eval_accuracy``, for preferences,
        is the share of pairs in which the chosen reply comes out ahead."""
        settings = self._settings(recipe, stage, origin)
        with tempfile.TemporaryDirectory(prefix="llmframework-eval-") as work:
            work = Path(work)
            count = dataset_files(stage["kind"], "eval", records, work / "data")
            model_dir = self._model_dir(recipe, origin)
            config = _write_json(work / "eval.yaml", {
                **settings["engine"],
                **self._weights(settings, model_dir, checkpoint),
                **self._reference(settings, model_dir, training=False),
                "do_train": False,
                "do_eval": True,
                "dataset_dir": str(work / "data"),
                "eval_dataset": "eval",
                "output_dir": str(work / "out"),
                "overwrite_output_dir": True,
                "per_device_eval_batch_size": EVAL_BATCH,
            })  # fmt: skip
            self._finish("train", config, work / OUTPUT_NAME, f"evaluating stage {stage['name']}")
            try:
                results = json.loads((work / "out" / "eval_results.json").read_text(encoding="utf-8"))
                metrics = {"eval_loss": float(results["eval_loss"]), "eval_records": float(count)}
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise BackendError("LLaMA-Factory finished an evaluation without reporting eval_loss",
                                   codes=["engine_failed"]) from error  # fmt: skip
            for name in ("eval_accuracy", "eval_rewards/accuracies"):  # a reward model's, a preference stage's
                if isinstance(results.get(name), (int, float)):
                    metrics["eval_accuracy"] = float(results[name])
        return metrics

    def export(self, checkpoint: Path, out_dir: Path, *, license: str | None = None) -> CheckpointInfo:
        """Write a self-contained ``transformers`` checkpoint: an adapter is merged into its
        full-precision base by the engine. A reward model keeps its value head beside the
        merged model. The result has no licence unless one is given."""
        checkpoint, out_dir = Path(checkpoint), Path(out_dir)
        license = None if license is None else canonical_license(license)  # M7
        meta = self._meta(checkpoint)
        out_dir.mkdir(parents=True, exist_ok=True)
        if meta["method"] == "full":
            for file in checkpoint.iterdir():
                if file.is_file() and file.name not in _TRAINER_STATE and not file.name.startswith("rng_state"):
                    shutil.copyfile(file, out_dir / file.name)
        else:
            with tempfile.TemporaryDirectory(prefix="llmframework-export-") as work:
                config = {"model_name_or_path": meta["base"]["path"], "adapter_name_or_path": str(checkpoint),
                          "finetuning_type": "lora", "export_dir": str(out_dir), "export_device": "cpu",
                          "export_legacy_format": False, "trust_remote_code": False}  # fmt: skip
                if meta.get("template"):
                    config["template"] = meta["template"]
                self._finish("export", _write_json(Path(work) / "export.yaml", config), Path(work) / OUTPUT_NAME,
                             f"merging the adapter of stage {meta['stage']}")  # fmt: skip
        for name in (*_TOKENIZER_FILES, VALUE_HEAD):
            if (checkpoint / name).is_file() and not (out_dir / name).is_file():
                shutil.copyfile(checkpoint / name, out_dir / name)
        if meta.get("kind") == "reward_model" and not (out_dir / VALUE_HEAD).is_file():
            raise BackendError(f"the reward model checkpoint {checkpoint} has no value head ({VALUE_HEAD})",
                               codes=["engine_failed"])  # fmt: skip
        front = f"---\nlicense: {license}\n---\n\n" if license else ""
        base = meta["base"]
        lines = [
            f"Produced by llmframework ({NAME} backend)."
            + (" A reward model: it scores a reply, with the value head in " + VALUE_HEAD + "."
               if meta.get("kind") == "reward_model" else ""),
            "",
            f"- recipe: `{meta['recipe']}`",
            f"- stage: `{meta['stage']}`, step {meta['step']}, method `{meta['method']}`",
            f"- base: `{base['id']}` at `{base['revision']}`" if base else "- base: none",
            f"- training checkpoint: `{tree_sha256(checkpoint)}`",
        ]
        (out_dir / "README.md").write_text(front + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return describe_directory(out_dir, out_dir.name)


# Settings of LLaMA-Factory that this backend sets anew for each launch.
_PER_LAUNCH = frozenset({
    "model_name_or_path", "adapter_name_or_path", "create_new_adapter", "do_train", "do_eval", "do_predict",
    "dataset_dir", "dataset", "eval_dataset", "output_dir", "overwrite_output_dir", "resume_from_checkpoint",
    "max_steps", "num_train_epochs", "per_device_train_batch_size", "per_device_eval_batch_size", "learning_rate",
    "logging_steps", "save_strategy", "save_steps", "save_only_model", "max_samples", "streaming", "val_size",
    "export_dir", "ref_model", "ref_model_adapters", "ref_model_quantization_bit",
})  # fmt: skip
