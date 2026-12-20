"""Recipe documents: static validation and preflight.

Spec: ``docs/SPEC.md`` §3 (invariants P1–P16).

A recipe document is a mapping (normally loaded from YAML)::

    spec: 1
    name: olmo3-7b-specialist
    init:
      mode: base                       # or: scratch
      checkpoint: allenai/Olmo-3-1025-7B
      revision: <40-hex commit>
      tokenizer_sha256: <64-hex>
      architecture_sha256: <64-hex>    # optional pin
      transforms:                      # optional, base only
        - {kind: moe_upcycle, experts: 8, top_k: 2, acknowledge: architecture-change}
    data: {manifest: <manifest id>, licenses: [Apache-2.0, CC-BY-4.0]}
    budget: {max_gpu_hours: 40, max_train_tokens: 5.0e7}
    abort: {loss_spike_factor: 3.0, on_nan: rollback}
    stages:
      - {name: sft, kind: sft, method: lora, max_seq_len: 4096}

For ``mode: scratch`` the ``init`` block instead holds ``blueprint`` (``family``,
``vocab_size``, ``d_model``, ``n_layers``, ``n_heads``, ``max_seq_len``, and ``moe`` when
the family is ``moe``), ``tokenizer_sha256``, ``seed`` and ``schedule``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TokenizerInfo:
    sha256: str
    vocab_size: int


@dataclass(frozen=True)
class CheckpointInfo:
    """What a backend reports about a checkpoint it resolved."""

    id: str
    revision: str  # the commit actually resolved
    tokenizer_sha256: str
    vocab_size: int
    family: str  # "dense" | "moe"
    architecture_sha256: str
    license: str
    max_positions: int


@dataclass(frozen=True)
class Recipe:
    name: str
    mode: str  # "base" | "scratch"
    doc: Mapping[str, Any]

    @property
    def hash(self) -> str:
        """SHA-256 of the canonical JSON form of the document."""
        raise NotImplementedError


def parse_recipe(doc: Mapping[str, Any]) -> Recipe:
    """Validate a recipe document on its own.

    Raises ``ValidationError`` carrying every problem found. Codes: ``unknown_mode``,
    ``ambiguous_init``, ``missing_checkpoint``, ``unpinned_revision``, ``missing_blueprint``,
    ``missing_tokenizer``, ``missing_seed``, ``missing_schedule``, ``missing_moe_config``,
    ``context_exceeds_blueprint``, ``transform_not_acknowledged``, ``missing_budget``,
    ``missing_abort_policy``, ``unpinned_manifest``.
    """
    raise NotImplementedError


def preflight(recipe: Recipe, *, tokenizer: TokenizerInfo, checkpoint: CheckpointInfo | None = None) -> None:
    """Check a valid recipe against the tokenizer and checkpoint it would actually use.

    Raises ``PreflightError`` carrying every problem found. Codes: ``tokenizer_mismatch``,
    ``vocab_mismatch``, ``revision_mismatch``, ``architecture_mismatch``,
    ``license_not_allowed``, ``checkpoint_required``.
    """
    raise NotImplementedError
