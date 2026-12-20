"""Post-training stages: provenance locks and curriculum ordering.

Spec: ``docs/SPEC.md`` §10.1 (L1–L5) and §10.4 (C1–C7).

A stage is a mapping::

    name: rlaif-1
    kind: constitutional_rlaif       # pretrain | sft | dpo | kto | reward_model | distillation |
                                     # constitutional_rlaif | honesty_calibration | agentic_rl |
                                     # context_extension
    starts_from: sft                 # optional: an earlier stage, or init. Default: the stage before
    data: {manifest: <manifest id>}  # optional: this stage's own data. Default: the recipe's
    max_seq_len: 8192
    position_extension: yarn         # only when max_seq_len exceeds the model's positions
    locks:
      - {role: constitution, id: principles, version: "1.2.0", sha256: <64-hex>}
      - {role: judge, id: org/judge-model, version: <40-hex commit>, sha256: <64-hex>}
    guardrail: {loss_spike_factor: 3.0}
    exit_gate: [{metric: tool_accuracy, max_regression: 0.01}]
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from llmframework.errors import ProvenanceLockError, ScheduleError, ValidationError

# Roles each stage kind must pin (L1).
REQUIRED_LOCKS: Mapping[str, tuple[str, ...]] = {
    "constitutional_rlaif": ("constitution", "judge"),
    "honesty_calibration": ("judge",),
    "distillation": ("teacher",),
}

FLOATING_VERSIONS = frozenset({"latest", "main", "master", "head", "stable", ""})

# pretrain trains on text and sft on conversations. dpo and reward_model train on
# preferences (a prompt with a better and a worse reply), kto on feedback (a conversation
# whose last reply is marked wanted or unwanted). A reward_model stage produces a scorer,
# not a language model, so no stage can start from it.
STAGE_KINDS = frozenset(
    {"pretrain", "sft", "dpo", "kto", "reward_model", "distillation", "constitutional_rlaif", "honesty_calibration",
     "agentic_rl", "context_extension"}
)  # fmt: skip

_SHA256 = re.compile(r"[0-9a-f]{64}")

# What a stage's ``starts_from`` says to start from the recipe's init, not from a stage.
INIT = "init"


@dataclass(frozen=True)
class Lock:
    role: str  # "constitution" | "teacher" | "judge"
    id: str
    version: str
    sha256: str


def _unique(codes: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(codes))


def lock_is_pinned(lock: Lock) -> bool:
    """Whether a lock names one immutable thing (L2)."""
    version = str(lock.version or "").strip().lower()
    return bool(lock.id) and version not in FLOATING_VERSIONS and bool(_SHA256.fullmatch(str(lock.sha256 or "")))


def _as_lock(entry: Any) -> Lock:
    if isinstance(entry, Lock):
        return entry
    entry = entry if isinstance(entry, Mapping) else {}
    return Lock(
        role=str(entry.get("role") or ""),
        id=str(entry.get("id") or ""),
        version=str(entry.get("version") or ""),
        sha256=str(entry.get("sha256") or ""),
    )


def stage_locks(stage: Mapping[str, Any]) -> tuple[Lock, ...]:
    """The locks a stage document declares."""
    return tuple(_as_lock(entry) for entry in stage.get("locks") or ())


def validate_stage(stage: Mapping[str, Any]) -> None:
    """Static check of one stage.

    Raises ``ValidationError`` with ``missing_lock:<role>`` (L1) or ``unpinned_lock:<role>``
    (L2: floating version, or a hash that is not 64 hex characters). Also ``unknown_kind``
    and ``duplicate_lock:<role>``.
    """
    name = stage.get("name") or "<unnamed>"
    kind = stage.get("kind")
    problems: list[tuple[str, str]] = []
    if kind not in STAGE_KINDS:
        problems.append(("unknown_kind", f"unknown stage kind {kind!r}"))

    locks = stage_locks(stage)
    by_role: dict[str, Lock] = {}
    for lock in locks:
        role = lock.role or "<no role>"
        if role in by_role and by_role[role] != lock:
            problems.append((f"duplicate_lock:{role}", f"two different locks for {role}"))
        by_role.setdefault(role, lock)
        if not lock_is_pinned(lock):
            problems.append((f"unpinned_lock:{role}", f"the {role} lock needs a fixed version and a SHA-256"))
    for role in REQUIRED_LOCKS.get(kind, ()):
        if role not in by_role:
            problems.append((f"missing_lock:{role}", f"a {kind} stage must pin its {role}"))

    if problems:
        raise ValidationError(
            f"stage {name}: " + "; ".join(message for _, message in problems),
            codes=_unique([code for code, _ in problems]),
        )


def check_locks(pinned: Sequence[Lock], observed: Mapping[str, Lock]) -> None:
    """Compare what a stage pinned with what is actually in use at run time (L3).

    Raises ``ProvenanceLockError`` with ``lock_drift:<role>`` or ``lock_missing:<role>``.
    """
    problems: list[tuple[str, str]] = []
    for lock in pinned:
        seen = observed.get(lock.role)
        if seen is None:
            problems.append((f"lock_missing:{lock.role}", f"no {lock.role} is in use, but one is pinned"))
        elif seen != lock:
            problems.append(
                (f"lock_drift:{lock.role}",
                 f"{lock.role} in use is {seen.id}@{seen.version} ({seen.sha256[:12]}…), "
                 f"pinned is {lock.id}@{lock.version} ({lock.sha256[:12]}…)")
            )  # fmt: skip
    if problems:
        raise ProvenanceLockError("; ".join(m for _, m in problems), codes=_unique([c for c, _ in problems]))


def verify_constitution(lock: Lock, text: bytes) -> None:
    """Raises ``ProvenanceLockError(codes=["lock_drift:constitution"])`` unless ``text``
    hashes to the lock (L4)."""
    actual = hashlib.sha256(text).hexdigest()
    if actual != lock.sha256:
        raise ProvenanceLockError(
            f"the constitution text hashes to {actual[:12]}…, but {lock.id}@{lock.version} is "
            f"locked to {lock.sha256[:12]}…",
            codes=["lock_drift:constitution"],
        )


def check_generated_shard(shard_lineage: Mapping[str, Any], pinned: Sequence[Lock]) -> None:
    """A shard generated by a teacher or judge may only be used by a recipe that pins the
    same lock for that role (L5). Raises ``ProvenanceLockError`` with
    ``generator_mismatch:<role>`` or ``generator_unpinned:<role>``."""
    generators = shard_lineage.get("generator")
    if not generators:
        return  # not generated data
    if isinstance(generators, (Mapping, Lock)):
        generators = [generators]
    pinned_by_role: dict[str, list[Lock]] = {}
    for lock in pinned:
        pinned_by_role.setdefault(lock.role, []).append(lock)
    problems: list[tuple[str, str]] = []
    for generator in map(_as_lock, generators):
        candidates = pinned_by_role.get(generator.role)
        if not candidates:
            problems.append(
                (f"generator_unpinned:{generator.role}",
                 f"data generated by {generator.role} {generator.id}@{generator.version}, "
                 f"but the recipe pins no {generator.role}")
            )  # fmt: skip
        elif generator not in candidates:
            problems.append(
                (f"generator_mismatch:{generator.role}",
                 f"data generated by {generator.role} {generator.id}@{generator.version}, "
                 f"which is not the {generator.role} the recipe pins")
            )  # fmt: skip
    if problems:
        raise ProvenanceLockError("; ".join(m for _, m in problems), codes=_unique([c for c, _ in problems]))


def start_of(stages: Sequence[Mapping[str, Any]], name: str) -> str | None:
    """The stage whose promoted checkpoint stage ``name`` starts from, or None when it
    starts from the recipe's init. A stage starts from the one before it unless it says
    otherwise with ``starts_from`` (C7)."""
    names = [stage.get("name") for stage in stages]
    index = names.index(name)
    chosen = stages[index].get("starts_from")
    if chosen is None:
        return names[index - 1] if index else None
    return None if chosen == INIT else chosen


def validate_curriculum(stages: Sequence[Mapping[str, Any]], *, max_positions: int, max_growth: float = 4.0) -> None:
    """Check stage order (C1–C5, C7).

    Raises ``ScheduleError`` with ``context_not_monotonic``, ``context_exceeds_positions``,
    ``context_growth_too_large``, ``duplicate_stage``, ``missing_guardrail`` or
    ``missing_exit_gate`` (and ``missing_name`` / ``missing_context``); for where a stage
    starts, ``unknown_start``, ``starts_from_scorer`` and ``reserved_name``.

    Context is compared with the stage a stage starts from, which is the one before it
    unless it names another. A stage that declares ``position_extension`` raises the
    positions available to the stages that start from it.
    """
    problems: list[tuple[str, str]] = []
    seen: dict[str, Mapping[str, Any]] = {}
    left: dict[str, tuple[int | None, float]] = {}  # stage → the context and positions it ends with
    before: tuple[int | None, float] = (None, max_positions)
    for index, stage in enumerate(stages):
        name = stage.get("name")
        label = name or f"#{index + 1}"
        if not name:
            problems.append(("missing_name", f"stage {label} has no name"))
        elif name in seen:
            problems.append(("duplicate_stage", f"stage name {name} is used twice"))  # C4
        elif name == INIT:
            problems.append(("reserved_name", f"a stage cannot be called {INIT}: that names the recipe's init"))
        if not stage.get("guardrail"):
            problems.append(("missing_guardrail", f"stage {label} declares no guardrail"))  # C5
        if not stage.get("exit_gate"):
            problems.append(("missing_exit_gate", f"stage {label} declares no exit gate"))  # C5

        start, parent = stage.get("starts_from"), stages[index - 1] if index else None  # C7
        previous, positions = before
        if start == INIT:
            (previous, positions), parent = (None, max_positions), None
        elif isinstance(start, str) and start in seen and start != name:
            (previous, positions), parent = left.get(start, before), seen[start]
        elif start is not None:
            problems.append(("unknown_start", f"stage {label} starts from {start!r}, which is not an earlier stage or {INIT}"))
        if parent is not None and parent.get("kind") == "reward_model":
            problems.append(
                ("starts_from_scorer",
                 f"stage {label} would start from {parent.get('name')}, a reward model, which is not trained "
                 f"further; say which stage it starts from with starts_from")
            )  # fmt: skip
        if name:
            seen.setdefault(name, stage)

        length = stage.get("max_seq_len")
        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            problems.append(("missing_context", f"stage {label} needs a positive max_seq_len"))
            length = previous
        elif previous is not None:
            if length < previous:  # C1
                problems.append(("context_not_monotonic", f"stage {label} shrinks context {previous} → {length}"))
            elif length > previous * max_growth:  # C3
                problems.append(
                    ("context_growth_too_large",
                     f"stage {label} grows context {previous} → {length}, more than {max_growth:g}×")
                )  # fmt: skip
        if length is not None and length > positions:  # C2
            if stage.get("position_extension"):
                positions = length
            else:
                problems.append(
                    ("context_exceeds_positions",
                     f"stage {label} needs {length} positions, the model has {positions}; "
                     f"declare a position_extension")
                )  # fmt: skip
        before = (length, positions)
        if name:
            left.setdefault(name, before)
    if problems:
        raise ScheduleError("; ".join(m for _, m in problems), codes=_unique([c for c, _ in problems]))


def next_stage(stages: Sequence[Mapping[str, Any]], promoted: Sequence[str]) -> str | None:
    """The stage to run next given the stages whose checkpoints were promoted, in order.

    Returns ``None`` when all are done. Raises ``ScheduleError(codes=["stage_skipped"])``
    if ``promoted`` is not a prefix of the curriculum (C6).
    """
    names = [stage.get("name") for stage in stages]
    done = list(promoted)
    if done != names[: len(done)]:
        position = next((i for i, (a, b) in enumerate(zip(done, names)) if a != b), min(len(done), len(names)))
        expected = names[position] if position < len(names) else None
        raise ScheduleError(
            f"promoted stages {done} are not the start of the curriculum {names}"
            + (f"; {expected} has not been promoted" if expected else ""),
            codes=["stage_skipped"],
        )
    return names[len(done)] if len(done) < len(names) else None
