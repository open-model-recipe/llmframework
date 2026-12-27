"""The contract every training backend implements. See ``docs/SPEC.md`` §12.

The core owns the rules (data order, guardrails, budget, gates, the run record); a backend
only describes what it is given, renders a stage into its engine's configuration, and runs
it. ``llmframework.run`` drives a backend through this interface and nothing else.

This module is pure: it imports no training library.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Protocol

from llmframework.dataloader import DeterministicLoader
from llmframework.ingest import RecordStore
from llmframework.manifest import canonical_json, sha256_file
from llmframework.recipe import ROUTED_TRANSFORMS, TRANSFORMS, CheckpointInfo, Recipe, TokenizerInfo
from llmframework.stages import STAGE_KINDS

MODES = frozenset({"base", "scratch"})
FAMILIES = frozenset({"dense", "moe"})
METHODS = frozenset({"full", "lora", "qlora"})
# What a backend may declare: modes, model families, methods, stage kinds, transforms.
CAPABILITIES = MODES | FAMILIES | METHODS | STAGE_KINDS | TRANSFORMS | {"multi_gpu"}

# Stage ``params`` the run loop reads itself. Everything else in ``params`` is the backend's.
COMMON_PARAMS = frozenset({"batch_size", "epochs", "max_steps", "checkpoint_every"})


def stage_method(recipe: Recipe, stage: Mapping[str, Any]) -> str:
    """The stage's training method. Default: LoRA on a base checkpoint, full training from scratch."""
    return stage.get("method") or ("lora" if recipe.mode == "base" else "full")


def stage_needs(recipe: Recipe, stage: Mapping[str, Any], checkpoint: CheckpointInfo | None = None) -> frozenset[str]:
    """The capabilities a backend must declare to run ``stage`` (B1)."""
    transforms = [t.get("kind") for t in recipe.init.get("transforms") or ()]
    if recipe.mode == "scratch":
        family = recipe.init["blueprint"]["family"]
    else:
        family = "moe" if ROUTED_TRANSFORMS & set(transforms) else (checkpoint.family if checkpoint else "dense")
    return frozenset({recipe.mode, family, stage_method(recipe, stage), stage.get("kind"), *transforms})


def tree_sha256(path: Path) -> str:
    """Content hash of a directory (or a single file): the names and SHA-256 of every file
    under it. Used to identify a checkpoint by what it contains.

    Files in a folder whose name starts with a dot are not part of it: a download tool's
    own notes (``.cache``) or a ``.git`` are not the model, and change when nothing else has."""
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    files = sorted(p for p in path.rglob("*")
                   if p.is_file() and not any(part.startswith(".") for part in p.relative_to(path).parts[:-1]))  # fmt: skip
    listing = [[p.relative_to(path).as_posix(), sha256_file(p)] for p in files]
    return hashlib.sha256(canonical_json(listing).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrainState:
    """Where a call to ``train`` starts."""

    step: int = 0  # the next step to run
    checkpoint: str | None = None  # a checkpoint ``train`` wrote earlier; None: the stage's starting point
    lr_scale: float = 1.0  # multiplies the learning rate; lowered by the core after a rollback


@dataclass(frozen=True)
class Event:
    """What ``train`` reports.

    ``loss``        step = the step just run; data: ``loss``, ``tokens``, optionally ``expert_load``
    ``checkpoint``  step = steps completed;   data: ``path``
    ``done``        step = steps completed;   data: ``path`` of the final checkpoint
    """

    step: int
    kind: str
    data: Mapping[str, Any]


@dataclass(frozen=True)
class ProbeResult:
    peak_vram_gib: float | None  # None when the device cannot report it (a CPU)
    tokens_per_second: float
    steps: int


class Batches:
    """The training data as a backend sees it: the records of each step, in the core's order."""

    def __init__(self, loader: DeterministicLoader, store: RecordStore):
        self.loader, self._store = loader, store

    def records(self, step: int, rank: int = 0) -> list[dict]:
        return [self._store.get(address) for address in self.loader.batch(step, rank)]


class Backend(Protocol):
    """``origin`` is where a stage starts: the checkpoint exported by the stage before it,
    or None for the first stage, which starts from the recipe's ``init``."""

    name: str

    def capabilities(self) -> frozenset[str]:
        """Subset of ``CAPABILITIES``. A stage that needs more is refused before any work (B1)."""

    def versions(self) -> Mapping[str, str]:
        """The engine's software versions, for the run record."""

    def describe_tokenizer(self, recipe: Recipe) -> TokenizerInfo:
        """The tokenizer this backend would train ``recipe`` with: its hash and vocabulary size."""

    def describe_checkpoint(self, ref: str, revision: str) -> CheckpointInfo:
        """Resolve a checkpoint and report its revision, tokenizer hash, architecture and licence."""

    def render(self, recipe: Recipe, stage: Mapping[str, Any], out_dir: Path, *,
               origin: Path | None = None) -> list[Path]:  # fmt: skip
        """Write the engine's configuration for ``stage``, for review; returns the files.
        Raises ``PreflightError`` if the stage asks for something the engine cannot do."""

    def probe(self, recipe: Recipe, stage: Mapping[str, Any], data: Batches, steps: int, *,
              origin: Path | None = None) -> ProbeResult:  # fmt: skip
        """Run a few real steps without saving anything; measure throughput and peak memory."""

    def train(self, recipe: Recipe, stage: Mapping[str, Any], data: Batches, start: TrainState, *,
              out_dir: Path, total_steps: int, checkpoint_every: int,
              origin: Path | None = None) -> Iterator[Event]:  # fmt: skip
        """Train from ``start`` to ``total_steps``, yielding events as they happen.

        Must be lazy: nothing after an event may run until the next one is asked for, so
        that the core can stop a run on a bad step before a checkpoint of it is written.
        """

    def evaluate(self, recipe: Recipe, stage: Mapping[str, Any], checkpoint: Path | None,
                 records: Iterable[dict], *, origin: Path | None = None) -> Mapping[str, float]:  # fmt: skip
        """Metrics of ``checkpoint`` (None: the stage's starting point) on held-out records."""

    def export(self, checkpoint: Path, out_dir: Path) -> CheckpointInfo:
        """Write a portable, self-contained checkpoint and describe it. This is what the
        next stage starts from, possibly on a different backend, so it must not depend on
        anything outside ``out_dir``."""
