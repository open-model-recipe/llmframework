"""The contract every training backend implements. See ``docs/ARCHITECTURE.md``.

The core owns the rules (data order, guardrails, gates); a backend only renders a stage
into its engine's native configuration and runs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Protocol

from llmframework.dataloader import DeterministicLoader
from llmframework.recipe import CheckpointInfo, Recipe

CAPABILITIES = frozenset({"base", "scratch", "dense", "moe", "full", "lora", "qlora", "rl", "multi_gpu"})


@dataclass(frozen=True)
class ProbeResult:
    peak_vram_gib: float
    tokens_per_second: float
    steps: int


@dataclass(frozen=True)
class Event:
    step: int
    kind: str  # "loss" | "expert_load" | "checkpoint" | "done"
    data: Mapping[str, Any]


class Backend(Protocol):
    name: str

    def capabilities(self) -> frozenset[str]:
        """Subset of ``CAPABILITIES``. Preflight rejects a stage the backend cannot run."""

    def describe_checkpoint(self, ref: str, revision: str) -> CheckpointInfo:
        """Resolve a checkpoint and report its tokenizer hash, architecture and licence."""

    def render(self, recipe: Recipe, stage: Mapping[str, Any], out_dir: Path) -> list[Path]:
        """Write the engine's native configuration for ``stage``; returns the files."""

    def probe(self, recipe: Recipe, stage: Mapping[str, Any], steps: int) -> ProbeResult:
        """Run a few real steps and measure peak memory and throughput."""

    def train(self, recipe: Recipe, stage: Mapping[str, Any], loader: DeterministicLoader,
              state: Mapping[str, Any] | None) -> Iterator[Event]:  # fmt: skip
        """Train, yielding events. Guardrail and promotion decisions belong to the core."""

    def export(self, checkpoint: Path, out_dir: Path) -> CheckpointInfo:
        """Write a portable checkpoint and describe it."""
