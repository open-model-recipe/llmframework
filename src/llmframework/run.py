"""Run one stage of a recipe through a backend.

Spec: ``docs/SPEC.md`` §12 (invariants B1–B8) and §8 (the run record).

The backend trains; everything that decides is here: whether the run may start, whether a
step was acceptable, when to roll back, when the budget is spent, whether the result is
promoted. A backend that misbehaves can waste compute, but it cannot promote a checkpoint,
skip a guardrail or change the order of the data.

This module is pure: it imports no training library.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from llmframework.backends.base import (
    Backend,
    Batches,
    ProbeResult,
    TrainState,
    stage_needs,
    tree_sha256,
)
from llmframework.dataloader import DeterministicLoader
from llmframework.errors import (
    BackendError,
    PreflightError,
    RecipeError,
    ResumeError,
    ScheduleError,
    TamperError,
    ValidationError,
)
from llmframework.gates import Decision, EvalReport, Failure, evaluate_promotion
from llmframework.guardrails import Action, StabilityMonitor
from llmframework.ingest import RecordStore, read_records
from llmframework.manifest import Manifest, select_shards, sha256_file, verify_manifest
from llmframework.record import SPEC_VERSION, RunRecord, read_record
from llmframework.recipe import CheckpointInfo, Recipe, TokenizerInfo, preflight
from llmframework.stages import next_stage, stage_locks

RECORD_NAME = "record.jsonl"
# What a rollback changes (§9): the learning rate, by this factor, every time.
ROLLBACK_LR_FACTOR = 0.5
# A probe that peaks above this share of the device's memory blocks the run (§4.3).
PROBE_VRAM_LIMIT = 0.95
EVAL_OVERLAP_FLAG = "eval_overlaps_training"
EXPORT_NAME = "export"

DEFAULT_BATCH_SIZE = 8
DEFAULT_CHECKPOINT_EVERY = 100


@dataclass(frozen=True)
class Plan:
    batch_size: int
    total_steps: int
    checkpoint_every: int


@dataclass(frozen=True)
class StageResult:
    # "promoted": trained and passed its exit gate.  "blocked": trained, gate did not pass.
    # "aborted": a guardrail stopped the run.        "budget_exhausted": the budget did.
    status: str
    stage: str
    steps: int  # steps completed and kept
    rollbacks: int
    train_tokens: int  # everything processed, including work that was rolled back
    gpu_hours: float
    checkpoint: Path | None  # the final checkpoint, or the last good one if the run stopped early
    decision: Decision | None
    reason: str | None  # why the run stopped early
    losses: tuple[tuple[int, float], ...]  # accepted (step, loss) pairs from this call
    record: Path
    exported: Path | None = None  # the portable checkpoint of a promoted stage: what the next stage starts from


@dataclass(frozen=True)
class Dataset:
    """A training set and the held-out set its stages are judged on. ``run_recipe`` gives
    each stage the dataset whose manifest the stage pins (D7)."""

    manifest: Manifest
    root: Path
    eval_manifest: Manifest | None = None
    eval_root: Path | None = None  # default: ``root``


@dataclass(frozen=True)
class RecipeResult:
    status: str  # the status of the last stage that ran
    stages: tuple[StageResult, ...]
    complete: bool  # every stage of the recipe was promoted
    checkpoint: Path | None  # the exported checkpoint of the last promoted stage


def _whole(value: Any, minimum: int = 1) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def batch_size_of(stage: Mapping[str, Any]) -> int:
    size = (stage.get("params") or {}).get("batch_size", DEFAULT_BATCH_SIZE)
    if not _whole(size):
        raise ValidationError("params.batch_size must be a whole number of at least 1", codes=["invalid_param"])
    return size


def plan_stage(stage: Mapping[str, Any], steps_per_epoch: int) -> Plan:
    """How long a stage runs: ``params.max_steps`` if given, else ``params.epochs`` (default 1)."""
    params = stage.get("params") or {}
    problems = []
    max_steps, epochs = params.get("max_steps"), params.get("epochs", 1)
    every = params.get("checkpoint_every", DEFAULT_CHECKPOINT_EVERY)
    if max_steps is not None and not _whole(max_steps):
        problems.append("params.max_steps must be a whole number of at least 1")
    if isinstance(epochs, bool) or not isinstance(epochs, (int, float)) or not (math.isfinite(epochs) and epochs > 0):
        problems.append("params.epochs must be a number greater than 0")
    if not _whole(every):
        problems.append("params.checkpoint_every must be a whole number of at least 1")
    if problems:
        raise ValidationError("; ".join(problems), codes=["invalid_param"])
    total = max_steps if max_steps is not None else math.ceil(epochs * steps_per_epoch)
    return Plan(batch_size_of(stage), total, min(every, total))


def check_stage(recipe: Recipe, stage: Mapping[str, Any], backend: Backend, manifest: Manifest | None,
                ) -> tuple[TokenizerInfo | None, CheckpointInfo | None]:  # fmt: skip
    """Everything that can be checked before any compute is spent (B1, B2, §3).

    Raises ``PreflightError`` carrying every problem: ``manifest_mismatch``,
    ``backend_cannot:<capability>``, and the codes of ``llmframework.recipe.preflight``.
    """
    problems: list[tuple[str, str]] = []

    def collect(error: RecipeError) -> None:
        problems.extend((code, str(error)) for code in error.codes)

    pinned = recipe.manifest_of(stage["name"])  # B2, D7
    if manifest is None:
        problems.append(("manifest_mismatch",
                         f"stage {stage['name']} pins manifest {pinned[:12]}…, which was not given"))  # fmt: skip
    elif manifest.id != pinned:
        problems.append(("manifest_mismatch",
                         f"stage {stage['name']} pins manifest {pinned[:12]}…, this is {manifest.id[:12]}…"))  # fmt: skip
    checkpoint = tokenizer = None
    if recipe.mode == "base":
        try:
            checkpoint = backend.describe_checkpoint(recipe.init["checkpoint"], recipe.init["revision"])
        except PreflightError as error:
            collect(error)
    needs = stage_needs(recipe, stage, checkpoint)
    for need in sorted(needs - backend.capabilities()):  # B1
        problems.append((f"backend_cannot:{need}", f"the {backend.name} backend does not support {need}"))
    if "moe" in needs and recipe.guardrail(stage["name"]).min_router_entropy is None:  # S6
        problems.append(("missing_router_guardrail",
                         f"stage {stage['name']} trains a mixture-of-experts model: its guardrail (or the recipe's "
                         f"abort policy) needs min_router_entropy"))  # fmt: skip
    if recipe.mode == "scratch" or checkpoint is not None:
        try:
            tokenizer = backend.describe_tokenizer(recipe)
            preflight(recipe, tokenizer=tokenizer, checkpoint=checkpoint)
        except PreflightError as error:
            collect(error)
    if problems:
        codes = list(dict.fromkeys(code for code, _ in problems))
        raise PreflightError("; ".join(dict.fromkeys(message for _, message in problems)), codes=codes)
    return tokenizer, checkpoint


def check_probe(probe: ProbeResult, vram_gib: float | None) -> None:
    """Raises ``PreflightError(codes=["probe_exceeds_vram"])`` when measured memory leaves no headroom."""
    if vram_gib is not None and probe.peak_vram_gib is not None and probe.peak_vram_gib > PROBE_VRAM_LIMIT * vram_gib:
        raise PreflightError(
            f"a probe of {probe.steps} steps peaked at {probe.peak_vram_gib:.2f} GiB, above "
            f"{PROBE_VRAM_LIMIT:.0%} of the device's {vram_gib:g} GiB",
            codes=["probe_exceeds_vram"],
        )


def _plain(value: Any) -> Any:
    """A value fit for the run record: JSON has no NaN or infinity, so they become text."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(item) for item in (sorted(value) if isinstance(value, (set, frozenset)) else value)]
    if isinstance(value, Path):
        return value.as_posix()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resume_point(entries: list[dict], recipe: Recipe, stage_name: str) -> dict | None:
    """The last position a recorded run can continue from (B7), or None to start again from
    step 0. Raises ``ResumeError`` if the record belongs to another recipe or stage, or the
    run already finished."""
    start = entries[0] if entries else {}
    problems = []
    if start.get("kind") != "start":
        problems.append("not_a_run_record")
    else:
        if start.get("recipe") != recipe.hash:
            problems.append("recipe_mismatch")
        if start.get("stage") != stage_name:
            problems.append("stage_mismatch")
    if any(entry.get("kind") == "end" for entry in entries):
        problems.append("already_finished")
    if problems:
        raise ResumeError(f"this run record cannot be resumed: {', '.join(problems)}", codes=problems)
    positions = [entry for entry in entries if entry.get("kind") in ("checkpoint", "rollback")]
    return positions[-1] if positions else None


def _stage_index(recipe: Recipe, stage_name: str) -> int:
    return [stage.get("name") for stage in recipe.stages].index(recipe.stage(stage_name)["name"])


def _absolute(path: Path | str | None) -> Path | None:
    """A backend may hand a folder to another program, which runs somewhere else: every
    folder of a run is absolute from the start. Not ``resolve()``, which follows links and
    would change the path the user gave."""
    return None if path is None else Path(os.path.abspath(path))


def run_stage(
    recipe: Recipe,
    stage_name: str,
    *,
    backend: Backend,
    manifest: Manifest,
    data_root: Path,
    out_dir: Path,
    eval_manifest: Manifest | None = None,
    eval_root: Path | None = None,
    origin: Path | None = None,
    spent_before: tuple[int, float] = (0, 0.0),
    export: bool = True,
    resume: bool = False,
    verify: bool = True,
    probe_steps: int = 0,
    hardware: Any = None,  # recorded as given; ``vram_gib`` is read from it for the probe check
    devices: int = 1,
    clock: Callable[[], float] = time.monotonic,
    now: Callable[[], str] = _utc_now,
) -> StageResult:
    """Train one stage and decide on promotion.

    The first stage starts from the recipe's ``init``. Any later stage starts from
    ``origin``, the checkpoint exported by the stage it starts from (the one before it, or
    the one its ``starts_from`` names), and is refused without one (C6, C7); ``run_recipe``
    supplies it. ``manifest`` is the one the stage pins: its own, or the recipe's (D7).
    ``spent_before`` is the (tokens, device-hours) earlier stages used, which count against
    the same budget (B5).

    ``out_dir`` receives the run record, the backend's rendered configuration, the
    checkpoints and, for a promoted stage, the exported checkpoint. A directory that
    already holds a run is only continued with ``resume=True`` (A3). Without an evaluation
    set the exit gate cannot be established, so the result is ``blocked`` (B6).
    """
    out_dir, data_root = _absolute(out_dir), _absolute(data_root)
    eval_root, origin = _absolute(eval_root), _absolute(origin)
    stage = recipe.stage(stage_name)
    index = _stage_index(recipe, stage_name)
    start = recipe.start_of(stage["name"])
    if start is not None and origin is None:  # C6
        raise ScheduleError(
            f"stage {stage_name} starts from the promoted checkpoint of {start}; none was given",
            codes=["stage_skipped"],
        )
    if start is None and origin is not None:
        raise ScheduleError(f"{stage_name} starts from the recipe's init, not from a checkpoint", codes=["unexpected_origin"])
    origin = None if origin is None else Path(origin)
    origin_sha = None if origin is None else tree_sha256(origin)
    out_dir, data_root = Path(out_dir), Path(data_root)
    record_path = out_dir / RECORD_NAME
    resumed = None
    if record_path.exists():
        if not resume:
            raise ResumeError(f"{out_dir} already holds a run; pass resume=True to continue it", codes=["run_exists"])
        resumed = read_record(record_path)

    # ---- before any compute: B1, B2, §3
    tokenizer, checkpoint = check_stage(recipe, stage, backend, manifest)
    routed = "moe" in stage_needs(recipe, stage, checkpoint)  # a model with a router to watch (S6)
    if verify:
        verify_manifest(manifest, data_root)  # M2, M3
    policy = recipe.license_policy
    batch_size = batch_size_of(stage)
    position = _resume_point(resumed, recipe, stage_name) if resumed is not None else None
    if resumed is not None and resumed[0].get("origin") != origin_sha:  # B7
        raise ResumeError("this run started from a different checkpoint", codes=["origin_mismatch"])
    seed = recipe.init.get("seed", 0) + index  # each stage shuffles differently, and reproducibly
    if position is not None:
        loader = DeterministicLoader.resume(position["loader"], manifest, batch_size=batch_size, policy=policy)  # D4
    else:
        loader = DeterministicLoader(manifest, seed=seed, batch_size=batch_size, policy=policy)
    plan = plan_stage(stage, loader.steps_per_epoch)
    data = Batches(loader, RecordStore(manifest, data_root))
    rendered = backend.render(recipe, stage, out_dir / "config", origin=origin)  # may refuse the stage

    if probe_steps:
        probe = backend.probe(recipe, stage, data, probe_steps, origin=origin)
        vram = hardware.get("vram_gib") if isinstance(hardware, Mapping) else getattr(hardware, "vram_gib", None)
        check_probe(probe, vram)
    else:
        probe = None

    # ---- the run record (A1–A3)
    record = RunRecord(record_path)
    if resumed is None:
        record.append(
            "start",
            spec=SPEC_VERSION,
            time=now(),
            recipe=recipe.hash,
            recipe_name=recipe.name,
            stage=stage_name,
            stage_index=index,
            origin=origin_sha,
            spent_before={"train_tokens": spent_before[0], "gpu_hours": spent_before[1]},
            manifest=manifest.id,
            data=loader.data_id,
            backend={"name": backend.name, "versions": _plain(dict(backend.versions()))},
            tokenizer=_plain(tokenizer),
            checkpoint=_plain(checkpoint),
            plan=_plain(plan),
            config={path.name: sha256_file(path) for path in rendered},
            hardware=_plain(hardware),
            devices=devices,
            probe=_plain(probe),
        )
    else:
        record.append("resume", time=now(), step=position["step"] if position else 0)

    state = TrainState()
    tokens, prior_hours, rollbacks = 0, 0.0, 0
    if position is not None:
        state = TrainState(position["step"], position["path"], position["lr_scale"])
        tokens, prior_hours, rollbacks = position["train_tokens"], position["gpu_hours"], position["rollbacks"]
    monitor = StabilityMonitor(recipe.guardrail(stage_name), rollbacks=rollbacks)
    budget = recipe.budget
    on_nan = recipe.doc["abort"].get("on_nan", "rollback")
    started = clock()

    def spent() -> float:
        return prior_hours + (clock() - started) * devices / 3600.0

    def where(at: TrainState) -> dict[str, Any]:
        return {"step": at.step, "path": at.checkpoint, "lr_scale": at.lr_scale, "loader": loader.state(at.step),
                "train_tokens": tokens, "gpu_hours": spent(), "rollbacks": monitor.rollbacks}  # fmt: skip

    # ---- training, under the guardrails (B3–B5)
    losses: list[tuple[int, float]] = []
    good = state  # the last position known to be good
    status, reason, final = None, None, None

    def confirm(at: TrainState) -> TrainState:
        record.append("checkpoint", sha256=tree_sha256(Path(at.checkpoint)), **where(at))
        return at

    while status is None:
        rolled_back = False
        # A checkpoint just written is not yet known to be good: the loss that would show
        # its weights are damaged is the *next* step's. It is trusted once that step passes.
        pending = None
        events = backend.train(recipe, stage, data, state, out_dir=out_dir / "checkpoints",
                               total_steps=plan.total_steps, checkpoint_every=plan.checkpoint_every,
                               origin=origin)  # fmt: skip
        try:
            for event in events:
                if event.kind == "loss":
                    if routed and event.data.get("expert_load") is None:  # S6
                        raise BackendError(
                            f"the {backend.name} backend trained a mixture-of-experts model without reporting "
                            f"its expert load, so router collapse could not be watched for",
                            codes=["no_expert_load"],
                        )
                    tokens += int(event.data.get("tokens", 0))
                    loss = float(event.data["loss"])
                    action = monitor.observe(event.step, loss, expert_load=event.data.get("expert_load"))
                    if action is Action.CONTINUE:
                        losses.append((event.step, loss))
                        if pending is not None:
                            good, pending = confirm(pending), None
                    else:
                        why = monitor.last_reason
                        if why == "non_finite_loss" and on_nan == "abort":
                            action = Action.ABORT
                        record.append("guardrail", step=event.step, reason=why, loss=_plain(loss), action=action.value)
                        if action is Action.ABORT:
                            status, reason = "aborted", why
                        else:  # B4: back to the last good position, with something changed
                            state = good = dataclasses.replace(good, lr_scale=good.lr_scale * ROLLBACK_LR_FACTOR)
                            losses = [(step, value) for step, value in losses if step < state.step]
                            record.append("rollback", change={"lr_scale": state.lr_scale}, **where(state))
                            rolled_back = True
                        break
                    total_tokens, total_hours = spent_before[0] + tokens, spent_before[1] + spent()
                    if budget.check(gpu_hours=total_hours, train_tokens=total_tokens) is Action.ABORT:  # S5, B5
                        record.append("budget", step=event.step, train_tokens=total_tokens, gpu_hours=total_hours,
                                      limits=_plain(budget))  # fmt: skip
                        status, reason = "budget_exhausted", "budget"
                        break
                elif event.kind == "checkpoint":
                    pending = TrainState(event.step, str(event.data["path"]), state.lr_scale)
                elif event.kind == "done":
                    if pending is not None:  # the final checkpoint is judged by the exit gate instead
                        good, pending = confirm(pending), None
                    final = Path(event.data["path"])
                    status = "trained"
                    break
        finally:
            events.close()
        if status is None and not rolled_back:
            raise RuntimeError(f"the {backend.name} backend stopped before finishing the stage")

    result = dict(stage=stage_name, steps=good.step, rollbacks=monitor.rollbacks, train_tokens=tokens,
                  gpu_hours=spent(), losses=tuple(losses), record=record_path)  # fmt: skip
    if status != "trained":
        record.append("end", time=now(), status=status, reason=reason, **where(good))
        last = Path(good.checkpoint) if good.checkpoint else None
        return StageResult(status=status, checkpoint=last, decision=None, reason=reason, **result)

    # ---- evaluation and the exit gate (B6, B8)
    locks = {lock.role: lock.sha256 for lock in stage_locks(stage)}
    candidate, baseline = EvalReport({}, locks), None
    if eval_manifest is not None:
        held_out = select_shards(eval_manifest, None).included
        root = Path(eval_root) if eval_root is not None else data_root
        if verify:
            verify_manifest(eval_manifest, root)
        locks = {**locks, "eval_set": eval_manifest.id}
        trained_on = {shard.sha256 for shard in manifest.shards}
        flags = frozenset({EVAL_OVERLAP_FLAG} if any(s.sha256 in trained_on for s in held_out) else ())

        def records():
            return read_records(Manifest(shards=tuple(held_out)), root)

        baseline = EvalReport(dict(backend.evaluate(recipe, stage, None, records(), origin=origin)), locks)
        candidate = EvalReport(dict(backend.evaluate(recipe, stage, final, records(), origin=origin)), locks, flags)
    decision = evaluate_promotion(candidate, baseline, recipe.gates(stage_name))
    record.append(
        "gate",
        promoted=decision.promoted,
        failures=[[failure.metric, failure.reason] for failure in decision.failures],
        checkpoint=tree_sha256(final),
        candidate=_plain(dict(candidate.metrics)),
        baseline=None if baseline is None else _plain(dict(baseline.metrics)),
        locks=locks,
        flags=sorted(candidate.flags),
    )
    status = "promoted" if decision.promoted else "blocked"
    exported = None
    if decision.promoted and export:  # B9: what the next stage, or the user, takes away
        exported = out_dir / EXPORT_NAME
        described = backend.export(final, exported)
        record.append("export", path=EXPORT_NAME, sha256=tree_sha256(exported), described=_plain(described))
    record.append("end", time=now(), status=status, reason=None, **where(good))
    return StageResult(status=status, checkpoint=final, decision=decision, reason=None, exported=exported, **result)


def stage_dir(recipe: Recipe, out_dir: Path, stage_name: str) -> Path:
    """Where ``run_recipe`` keeps a stage: ``01-<name>``, ``02-<name>``, ... under ``out_dir``."""
    return Path(out_dir) / f"{_stage_index(recipe, stage_name) + 1:02d}-{stage_name}"


def _recorded_result(directory: Path, stage_name: str) -> StageResult | None:
    """The result of a stage that already ended, rebuilt from its record; None if it has not ended.

    Raises ``TamperError(codes=["checkpoint_modified"])`` if the exported checkpoint of a
    promoted stage no longer matches the hash in the record (B9).
    """
    path = directory / RECORD_NAME
    entries = read_record(path) if path.exists() else []
    end = next((entry for entry in entries if entry.get("kind") == "end"), None)
    if end is None:
        return None
    gate = next((entry for entry in entries if entry.get("kind") == "gate"), None)
    export = next((entry for entry in entries if entry.get("kind") == "export"), None)
    decision = None
    if gate is not None:
        decision = Decision(gate["promoted"], tuple(Failure(metric, reason) for metric, reason in gate["failures"]))
    exported = None
    if export is not None:
        exported = directory / export["path"]
        if not exported.is_dir() or tree_sha256(exported) != export["sha256"]:
            raise TamperError(f"the checkpoint exported by stage {stage_name} has changed since it was promoted",
                              codes=["checkpoint_modified"])  # fmt: skip
    return StageResult(
        status=end["status"], stage=stage_name, steps=end["step"], rollbacks=end["rollbacks"],
        train_tokens=end["train_tokens"], gpu_hours=end["gpu_hours"],
        checkpoint=Path(end["path"]) if end.get("path") else None, decision=decision, reason=end.get("reason"),
        losses=(), record=path, exported=exported,
    )  # fmt: skip


def run_recipe(
    recipe: Recipe,
    *,
    backend: Backend | Mapping[str, Backend],
    out_dir: Path,
    manifest: Manifest | None = None,
    data_root: Path | None = None,
    eval_manifest: Manifest | None = None,
    eval_root: Path | None = None,
    datasets: Sequence[Dataset] = (),
    resume: bool = False,
    verify: bool = True,
    **options: Any,
) -> RecipeResult:
    """Run every stage of a recipe in order, each from the checkpoint promoted by the stage
    it starts from: the one before it, unless its ``starts_from`` names another (C7).

    ``backend`` is one backend for every stage, or a backend per stage name. The data is
    ``manifest`` with ``data_root`` (and the evaluation set), or ``datasets`` when stages
    pin different manifests; each stage is given the one it pins (D7). The run stops at
    the first stage that is not promoted (C6), and all stages share the recipe's budget
    (B5). With ``resume=True``, stages that already ended are not run again: a promoted
    one hands its exported checkpoint on, any other outcome ends the recipe as it did
    before. ``options`` are passed to ``run_stage``.
    """
    out_dir = _absolute(out_dir)
    given = list(datasets)
    if manifest is not None:
        if data_root is None:
            raise ValueError("a manifest needs its data_root")
        given.insert(0, Dataset(manifest, Path(data_root), eval_manifest, eval_root))
    elif data_root is not None or eval_manifest is not None or eval_root is not None:
        raise ValueError("data_root and the evaluation set belong to manifest; with datasets, put them in each Dataset")
    if not given:
        raise ValueError("give the data: manifest and data_root, or datasets")
    by_id = {dataset.manifest.id: dataset for dataset in given}
    options.pop("export", None)  # the export is the hand-over between stages: always made
    stages = recipe.stages
    names = [stage["name"] for stage in stages]
    # With one dataset every stage is checked against it; with several, each against its own.
    data = {name: by_id.get(recipe.manifest_of(name), given[0] if len(given) == 1 else None) for name in names}
    if isinstance(backend, Mapping):
        missing = [name for name in names if name not in backend]
        if missing:
            raise PreflightError(f"no backend was given for: {', '.join(missing)}", codes=["no_backend"])
        backends = dict(backend)
    else:
        backends = {name: backend for name in names}

    if not resume and any((stage_dir(recipe, out_dir, name) / RECORD_NAME).exists() for name in names):
        raise ResumeError(f"{out_dir} already holds a run; pass resume=True to continue it", codes=["run_exists"])

    # Every stage is checked before the first one trains: no finding out at stage three
    # that its backend cannot run it (B1).
    problems: list[tuple[str, str]] = []
    for stage in stages:
        try:
            dataset = data[stage["name"]]
            check_stage(recipe, stage, backends[stage["name"]], None if dataset is None else dataset.manifest)
        except PreflightError as error:
            problems.extend((code, str(error)) for code in error.codes)
    if problems:
        codes = list(dict.fromkeys(code for code, _ in problems))
        raise PreflightError("; ".join(dict.fromkeys(message for _, message in problems)), codes=codes)
    if verify:
        for dataset in {id(dataset): dataset for dataset in data.values()}.values():
            verify_manifest(dataset.manifest, Path(dataset.root))
            if dataset.eval_manifest is not None:
                verify_manifest(dataset.eval_manifest, Path(dataset.eval_root if dataset.eval_root is not None else dataset.root))

    results: list[StageResult] = []
    promoted: list[str] = []
    exports: dict[str, Path | None] = {}
    tokens, hours = 0, 0.0
    while (name := next_stage(stages, promoted)) is not None:
        directory = stage_dir(recipe, out_dir, name)
        result = _recorded_result(directory, name)
        if result is None:
            dataset, start = data[name], recipe.start_of(name)
            result = run_stage(
                recipe, name, backend=backends[name], manifest=dataset.manifest, data_root=Path(dataset.root),
                out_dir=directory, eval_manifest=dataset.eval_manifest, eval_root=dataset.eval_root,
                origin=None if start is None else exports[start], spent_before=(tokens, hours),
                resume=(directory / RECORD_NAME).exists(), verify=False, **options,
            )  # fmt: skip
        results.append(result)
        tokens, hours = tokens + result.train_tokens, hours + result.gpu_hours
        if result.status != "promoted":
            break
        promoted.append(name)
        exports[name] = result.exported
    done: Sequence[StageResult] = results
    return RecipeResult(status=done[-1].status, stages=tuple(done), complete=promoted == names,
                        checkpoint=exports[promoted[-1]] if promoted else None)  # fmt: skip
