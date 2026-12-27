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
      - {name: dpo, kind: dpo, max_seq_len: 4096, data: {manifest: <manifest id>}}

A stage trains on the recipe's data unless it pins its own, and starts from the stage
before it unless ``starts_from`` names an earlier stage or ``init``.

For ``mode: scratch`` the ``init`` block instead holds ``blueprint`` (``family``,
``vocab_size``, ``d_model``, ``n_layers``, ``n_heads``, ``max_seq_len``, and ``moe`` when
the family is ``moe``), ``tokenizer_sha256``, ``seed`` and ``schedule``.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

from llmframework.errors import ManifestError, PreflightError, ScheduleError, ValidationError
from llmframework.gates import DivergenceGate, Gate
from llmframework.guardrails import Budget, StabilityPolicy
from llmframework.licenses import canonical_license
from llmframework.manifest import LicensePolicy, canonical_json
from llmframework.stages import start_of, validate_curriculum, validate_stage

SPEC_VERSION = 1
MODES = ("base", "scratch")
TRANSFORMS = frozenset({"moe_upcycle", "ternary_experts", "depth_upscale"})
# Transforms that give a dense checkpoint a router and experts: the result is a mixture of experts.
ROUTED_TRANSFORMS = frozenset({"moe_upcycle", "ternary_experts"})
ACKNOWLEDGEMENT = "architecture-change"
ON_NAN = frozenset({"rollback", "abort"})

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_BLUEPRINT_SIZES = ("vocab_size", "d_model", "n_layers", "n_heads", "max_seq_len")
# The kinds of model a blueprint can ask for (§3.2): a transformer, a transformer whose
# MLPs are mixtures of experts, and a MatMul-free model (ternary weights, no attention).
FAMILIES = ("dense", "moe", "matmulfree")

# Every field a recipe may contain (P17). ``params`` is the one free-form field: a mapping
# handed to the backend untouched. ``schedule`` and the parameters of a transform are
# free-form too.
_GUARDRAIL_FIELDS = frozenset({"loss_spike_factor", "window", "max_rollbacks", "min_router_entropy"})
FIELDS: Mapping[str, frozenset[str]] = {
    "recipe": frozenset({"spec", "name", "description", "init", "data", "budget", "abort", "stages"}),
    "init": frozenset({"mode", "checkpoint", "revision", "tokenizer_sha256", "architecture_sha256",
                       "transforms", "blueprint", "seed", "schedule"}),  # fmt: skip
    "blueprint": frozenset({"family", *_BLUEPRINT_SIZES, "moe", "params"}),
    "moe": frozenset({"experts", "top_k", "params"}),
    "data": frozenset({"manifest", "licenses"}),
    "budget": frozenset({"max_gpu_hours", "max_train_tokens"}),
    "abort": _GUARDRAIL_FIELDS | {"on_nan"},
    "stage": frozenset({"name", "kind", "method", "max_seq_len", "position_extension", "locks",
                        "guardrail", "exit_gate", "params", "starts_from", "data"}),  # fmt: skip
    "stage_data": frozenset({"manifest"}),
    "lock": frozenset({"role", "id", "version", "sha256"}),
    "guardrail": _GUARDRAIL_FIELDS,
    "gate": frozenset({"metric", "higher_is_better", "floor", "max_regression"}),
    "divergence_gate": frozenset({"reward_metric", "verified_metric", "max_gap"}),
}
# Fields the spec describes but nothing implements yet. Accepting them would be a promise
# the tool does not keep, so they are rejected by name (P18).
UNSUPPORTED = {"init.tokenizer_extension": "extending the tokenizer"}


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
    family: str  # "dense" | "moe" | "matmulfree"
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
        return hashlib.sha256(canonical_json(self.doc).encode("utf-8")).hexdigest()

    @property
    def init(self) -> Mapping[str, Any]:
        return self.doc["init"]

    @property
    def stages(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.doc.get("stages") or ())

    @property
    def manifest_id(self) -> str:
        """The manifest every stage trains on unless it pins its own."""
        return self.doc["data"]["manifest"]

    def manifest_of(self, name: str) -> str:
        """The manifest a stage trains on: its own ``data.manifest``, or the recipe's (D7)."""
        return (self.stage(name).get("data") or {}).get("manifest") or self.manifest_id

    @property
    def manifest_ids(self) -> tuple[str, ...]:
        """Every manifest the recipe trains on, in the order its stages first use them."""
        return tuple(dict.fromkeys(self.manifest_of(stage["name"]) for stage in self.stages))

    def start_of(self, name: str) -> str | None:
        """The stage that stage ``name`` starts from, or None for the recipe's init (C7)."""
        return start_of(self.stages, name)

    @property
    def license_policy(self) -> LicensePolicy | None:
        """The licence allow-list, or None when the recipe declares none."""
        licenses = self.doc["data"].get("licenses")
        return None if licenses is None else LicensePolicy(frozenset(licenses))

    @property
    def budget(self) -> Budget:
        """The hard limits a run is stopped at (S5)."""
        budget = self.doc["budget"]
        return Budget(budget.get("max_gpu_hours"), budget.get("max_train_tokens"))

    def stage(self, name: str) -> Mapping[str, Any]:
        for stage in self.stages:
            if stage.get("name") == name:
                return stage
        raise KeyError(f"no stage named {name!r}")

    def guardrail(self, name: str) -> StabilityPolicy:
        """The stability policy for a stage: its own guardrail, or the recipe's abort policy (C5)."""
        return _stability_policy(self.stage(name).get("guardrail") or self.doc["abort"])

    def gates(self, name: str) -> tuple[Gate | DivergenceGate, ...]:
        """The exit gate a stage's checkpoint must pass to be promoted (C5, C6)."""
        return tuple(_gate(entry) for entry in self.stage(name)["exit_gate"])


def _stability_policy(source: Mapping[str, Any]) -> StabilityPolicy:
    options = {key: source[key] for key in ("window", "max_rollbacks", "min_router_entropy") if key in source}
    return StabilityPolicy(loss_spike_factor=source["loss_spike_factor"], **options)


def _gate(entry: Mapping[str, Any]) -> Gate | DivergenceGate:
    if "reward_metric" in entry:
        return DivergenceGate(entry["reward_metric"], entry["verified_metric"], entry["max_gap"])
    return Gate(entry["metric"], entry.get("higher_is_better", True), entry.get("floor"), entry.get("max_regression"))


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _gate_problem(entry: Any) -> str | None:
    """Why an exit-gate entry cannot be used, or None."""
    if not isinstance(entry, Mapping):
        return "is not a mapping"
    if "reward_metric" in entry:
        if not all(isinstance(entry.get(key), str) and entry.get(key) for key in ("reward_metric", "verified_metric")):
            return "needs reward_metric and verified_metric"
        return None if _number(entry.get("max_gap")) else "needs a numeric max_gap"
    if not isinstance(entry.get("metric"), str) or not entry.get("metric"):
        return "needs a metric"
    floor, regression = entry.get("floor"), entry.get("max_regression")
    if floor is None and regression is None:
        return "needs a floor or a max_regression, or it can never block"
    if (floor is not None and not _number(floor)) or (regression is not None and not (_number(regression) and regression >= 0)):
        return "floor must be a number and max_regression a number that is not negative"
    if not isinstance(entry.get("higher_is_better", True), bool):
        return "higher_is_better must be true or false"
    return None


def _guardrail_problem(source: Any) -> str | None:
    if not isinstance(source, Mapping):
        return "is not a mapping"
    factor = source.get("loss_spike_factor")
    if not (_number(factor) and factor > 1):
        return "needs loss_spike_factor greater than 1"
    for key in ("window", "max_rollbacks"):
        if key in source and not (isinstance(source[key], int) and not isinstance(source[key], bool) and source[key] >= (key == "window")):
            return f"{key} must be a whole number"
    entropy = source.get("min_router_entropy")
    if entropy is not None and not (_number(entropy) and 0 <= entropy <= 1):
        return "min_router_entropy must be between 0 and 1"
    return None


def _is_hex(pattern: re.Pattern[str], value: Any) -> bool:
    return isinstance(value, str) and bool(pattern.fullmatch(value))


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def parse_recipe(doc: Mapping[str, Any]) -> Recipe:
    """Validate a recipe document on its own.

    Raises ``ValidationError`` carrying every problem found. Codes: ``unknown_mode``,
    ``ambiguous_init``, ``missing_checkpoint``, ``unpinned_revision``, ``missing_blueprint``,
    ``missing_tokenizer``, ``missing_seed``, ``missing_schedule``, ``missing_moe_config``,
    ``context_exceeds_blueprint``, ``transform_not_acknowledged``, ``conflicting_transforms``, ``missing_budget``,
    ``missing_abort_policy``, ``unpinned_manifest``.

    Also: ``not_a_mapping``, ``unsupported_spec``, ``missing_name``, ``invalid_blueprint``,
    ``unknown_transform``, ``invalid_architecture_pin``, ``invalid_licenses``,
    ``invalid_license`` (M7), ``missing_stages``, ``unknown_key`` (P17: a field the recipe
    format does not have, usually a misspelling), ``unsupported_feature`` (P18),
    ``invalid_guardrail``, ``invalid_gate``, and the stage and curriculum codes of
    ``llmframework.stages`` (``missing_lock:<role>``, ``missing_exit_gate``,
    ``context_not_monotonic``, ``duplicate_stage``, ...). A stage without its own guardrail
    uses the recipe's abort policy (C5).
    """
    if not isinstance(doc, Mapping):
        raise ValidationError("a recipe must be a mapping", codes=["not_a_mapping"])

    problems: list[tuple[str, str]] = []

    def problem(code: str, message: str) -> None:
        problems.append((code, message))

    def known(kind: str, path: str, mapping: Any) -> None:
        """P17, P18: every field must be one the format defines and the tool implements."""
        if not isinstance(mapping, Mapping):
            return
        for key in mapping:
            where = f"{path}.{key}" if path else str(key)
            if where in UNSUPPORTED:
                problem("unsupported_feature", f"{where}: {UNSUPPORTED[where]} is not implemented yet")
            elif key not in FIELDS[kind]:
                close = difflib.get_close_matches(str(key), FIELDS[kind], n=1)
                problem("unknown_key", f"{where} is not a recipe field" + (f"; did you mean {close[0]}?" if close else ""))

    known("recipe", "", doc)
    for section in ("init", "data", "budget", "abort"):
        known(section, section, doc.get(section))
    known("blueprint", "init.blueprint", _mapping(doc.get("init")).get("blueprint"))
    known("moe", "init.blueprint.moe", _mapping(_mapping(doc.get("init")).get("blueprint")).get("moe"))

    if doc.get("spec") != SPEC_VERSION:
        problem("unsupported_spec", f"spec must be {SPEC_VERSION}, got {doc.get('spec')!r}")
    name = doc.get("name")
    if not isinstance(name, str) or not name.strip():
        problem("missing_name", "the recipe needs a name")

    init = _mapping(doc.get("init"))
    mode = init.get("mode")
    stages = doc.get("stages")
    stages = [s for s in stages if isinstance(s, Mapping)] if isinstance(stages, (list, tuple)) else []

    if mode not in MODES:  # P1
        problem("unknown_mode", f"init.mode must be one of {', '.join(MODES)}; got {mode!r}")

    if not _is_hex(_HEX64, init.get("tokenizer_sha256")):  # P3, P10
        problem("missing_tokenizer", "init.tokenizer_sha256 must be the 64-hex SHA-256 of the tokenizer")

    if mode == "base":
        if not init.get("checkpoint"):
            problem("missing_checkpoint", "a base recipe must name its checkpoint")
        if not _is_hex(_HEX40, init.get("revision")):  # P2
            problem("unpinned_revision",
                    f"init.revision must be a full 40-hex commit, not {init.get('revision')!r}")  # fmt: skip
        if "blueprint" in init:  # P4
            problem("ambiguous_init", "a base recipe takes its architecture from the checkpoint, not a blueprint")
        if "architecture_sha256" in init and not _is_hex(_HEX64, init["architecture_sha256"]):
            problem("invalid_architecture_pin", "init.architecture_sha256 must be 64 hex characters")
        transforms = init.get("transforms") or []
        for index, transform in enumerate(transforms if isinstance(transforms, (list, tuple)) else [transforms]):
            transform = _mapping(transform)
            kind = transform.get("kind")
            if kind not in TRANSFORMS:
                problem("unknown_transform", f"transform #{index + 1}: unknown kind {kind!r}")
            if transform.get("acknowledge") != ACKNOWLEDGEMENT:  # P8
                problem("transform_not_acknowledged",
                        f"transform #{index + 1} ({kind}) needs `acknowledge: {ACKNOWLEDGEMENT}`")  # fmt: skip
        routed = [_mapping(transform).get("kind") for transform in (transforms if isinstance(transforms, (list, tuple)) else [transforms])
                  if _mapping(transform).get("kind") in ROUTED_TRANSFORMS]  # fmt: skip
        if len(routed) > 1:
            problem("conflicting_transforms",
                    f"{' and '.join(routed)} each turn the checkpoint into a mixture of experts: a recipe has one of them")  # fmt: skip

    if mode == "scratch":
        for field in ("checkpoint", "revision", "transforms"):  # P10
            if init.get(field):
                problem("ambiguous_init", f"a scratch recipe must not carry init.{field}")
        if isinstance(init.get("seed"), bool) or not isinstance(init.get("seed"), int):
            problem("missing_seed", "a scratch recipe needs an integer init.seed")
        if not _mapping(init.get("schedule")):
            problem("missing_schedule", "a scratch recipe needs init.schedule")
        blueprint = init.get("blueprint")
        if not isinstance(blueprint, Mapping) or not blueprint:
            problem("missing_blueprint", "a scratch recipe needs init.blueprint")
        else:
            family = blueprint.get("family")
            bad = [f for f in _BLUEPRINT_SIZES if not _positive_int(blueprint.get(f))]
            if family not in FAMILIES:
                bad.insert(0, "family")
            if bad:
                problem("invalid_blueprint", f"blueprint fields missing or invalid: {', '.join(bad)}")
            if family == "moe":  # P12
                moe = _mapping(blueprint.get("moe"))
                experts, top_k = moe.get("experts"), moe.get("top_k")
                if not (_positive_int(experts) and _positive_int(top_k) and top_k <= experts):
                    problem("missing_moe_config", "an moe blueprint needs moe.experts and moe.top_k (top_k ≤ experts)")
            limit = blueprint.get("max_seq_len")
            if _positive_int(limit):  # P13
                for stage in stages:
                    length = stage.get("max_seq_len")
                    if _positive_int(length) and length > limit:
                        problem("context_exceeds_blueprint",
                                f"stage {stage.get('name')} needs context {length}, the blueprint allows {limit}")  # fmt: skip

    budget = _mapping(doc.get("budget"))  # P14
    limits = [budget.get(key) for key in ("max_gpu_hours", "max_train_tokens") if budget.get(key) is not None]
    if not limits or not all(_positive(limit) for limit in limits):
        problem("missing_budget", "budget needs a positive max_gpu_hours and/or max_train_tokens")

    abort = _mapping(doc.get("abort"))  # P15
    factor = abort.get("loss_spike_factor")
    if not (_positive(factor) and factor > 1 and abort.get("on_nan") in ON_NAN):
        problem("missing_abort_policy",
                "abort needs loss_spike_factor (> 1) and on_nan (rollback or abort)")  # fmt: skip

    data = _mapping(doc.get("data"))
    if not _is_hex(_HEX64, data.get("manifest")):  # P16
        problem("unpinned_manifest", "data.manifest must be a manifest id (64 hex), not a path or a name")
    licenses = data.get("licenses")
    if licenses is not None:
        if not (isinstance(licenses, (list, tuple)) and licenses):
            problem("invalid_licenses", "data.licenses must be a non-empty list of licence identifiers")
        else:
            for entry in licenses:
                try:
                    canonical_license(entry)  # M7
                except ManifestError as error:
                    problem("invalid_license", f"data.licenses: {error}")

    if not stages:
        problem("missing_stages", "the recipe needs at least one stage")
    default_guardrail = abort if _guardrail_problem(abort) is None else None
    for index, stage in enumerate(stages):
        label = f"stages[{index}]" + (f" ({stage['name']})" if stage.get("name") else "")
        known("stage", label, stage)
        for lock in stage.get("locks") or ():
            known("lock", f"{label}.locks", lock)
        if "data" in stage:  # D7
            known("stage_data", f"{label}.data", stage["data"])
            if not _is_hex(_HEX64, _mapping(stage["data"]).get("manifest")):
                problem("unpinned_manifest", f"{label}.data.manifest must be a manifest id (64 hex), not a path or a name")
        if "guardrail" in stage:
            known("guardrail", f"{label}.guardrail", stage["guardrail"])
            trouble = _guardrail_problem(stage["guardrail"])
            if trouble:
                problem("invalid_guardrail", f"{label}.guardrail {trouble}")
        gates = stage.get("exit_gate")
        for entry in gates if isinstance(gates, (list, tuple)) else ():
            known("divergence_gate" if isinstance(entry, Mapping) and "reward_metric" in entry else "gate",
                  f"{label}.exit_gate", entry)  # fmt: skip
            trouble = _gate_problem(entry)
            if trouble:
                problem("invalid_gate", f"{label}.exit_gate entry {trouble}")
        if gates is not None and not isinstance(gates, (list, tuple)):
            problem("invalid_gate", f"{label}.exit_gate must be a list of gates")
        try:
            validate_stage(stage)
        except ValidationError as error:
            for code in error.codes:
                problem(code, str(error))
    try:  # C1, C3–C5. C2 (positions) is checked above for scratch and at preflight for base.
        inherited = [stage if stage.get("guardrail") or default_guardrail is None
                     else {**stage, "guardrail": default_guardrail} for stage in stages]  # fmt: skip
        validate_curriculum(inherited, max_positions=math.inf)
    except ScheduleError as error:
        for code in error.codes:
            problem(code, str(error))

    if problems:
        messages = list(dict.fromkeys(message for _, message in problems))
        raise ValidationError("; ".join(messages), codes=list(dict.fromkeys(code for code, _ in problems)))
    return Recipe(name=name, mode=mode, doc=copy.deepcopy(dict(doc)))


def preflight(recipe: Recipe, *, tokenizer: TokenizerInfo, checkpoint: CheckpointInfo | None = None) -> None:
    """Check a valid recipe against the tokenizer and checkpoint it would actually use.

    Raises ``PreflightError`` carrying every problem found. Codes: ``tokenizer_mismatch``,
    ``vocab_mismatch``, ``revision_mismatch``, ``architecture_mismatch``,
    ``license_not_allowed``, ``checkpoint_required``; also ``checkpoint_mismatch`` and
    ``context_exceeds_positions``.
    """
    problems: list[tuple[str, str]] = []
    init = recipe.init
    pinned_tokenizer = init["tokenizer_sha256"]

    if tokenizer.sha256 != pinned_tokenizer:  # P3, P11
        problems.append(("tokenizer_mismatch",
                         f"the tokenizer in use hashes to {tokenizer.sha256[:12]}…, "
                         f"the recipe pins {pinned_tokenizer[:12]}…"))  # fmt: skip

    if recipe.mode == "scratch":
        vocab = init["blueprint"]["vocab_size"]
        if vocab != tokenizer.vocab_size:  # P11
            problems.append(("vocab_mismatch",
                             f"blueprint.vocab_size is {vocab}, the tokenizer has {tokenizer.vocab_size}"))  # fmt: skip
    elif checkpoint is None:
        problems.append(("checkpoint_required", "a base recipe cannot be checked without its resolved checkpoint"))
    else:
        if checkpoint.id != init["checkpoint"]:
            problems.append(("checkpoint_mismatch",
                             f"resolved checkpoint {checkpoint.id}, the recipe names {init['checkpoint']}"))  # fmt: skip
        if checkpoint.revision != init["revision"]:  # P5
            problems.append(("revision_mismatch",
                             f"resolved revision {checkpoint.revision[:12]}…, pinned {init['revision'][:12]}…"))  # fmt: skip
        if checkpoint.tokenizer_sha256 != pinned_tokenizer:  # P3
            problems.append(("tokenizer_mismatch",
                             f"the checkpoint was trained with tokenizer {checkpoint.tokenizer_sha256[:12]}…, "
                             f"the recipe pins {pinned_tokenizer[:12]}…"))  # fmt: skip
        # A released model often has room for more tokens than its tokenizer uses; fewer is an error.
        if tokenizer.vocab_size > checkpoint.vocab_size:
            problems.append(("vocab_mismatch",
                             f"the checkpoint has room for {checkpoint.vocab_size} tokens, "
                             f"the tokenizer has {tokenizer.vocab_size}"))  # fmt: skip
        pin = init.get("architecture_sha256")
        if pin is not None and pin != checkpoint.architecture_sha256:  # P6
            problems.append(("architecture_mismatch",
                             f"the checkpoint's architecture hashes to {checkpoint.architecture_sha256[:12]}…, "
                             f"pinned {pin[:12]}…"))  # fmt: skip
        for transform in init.get("transforms") or ():
            if transform.get("kind") in ROUTED_TRANSFORMS and checkpoint.family != "dense":  # P9
                problems.append(("architecture_mismatch",
                                 f"{transform['kind']} needs a dense checkpoint; this one is {checkpoint.family}"))  # fmt: skip
        policy = recipe.license_policy
        try:
            checkpoint_license = canonical_license(checkpoint.license)
        except ManifestError:
            checkpoint_license = None  # not a licence identifier: cannot be on any allow-list
        if policy is not None and checkpoint_license not in policy.allowed:  # P7
            problems.append(("license_not_allowed",
                             f"the checkpoint's licence {checkpoint.license} is not on the recipe's allow-list"))  # fmt: skip
        positions = checkpoint.max_positions
        for stage in recipe.stages:  # C2
            length = stage.get("max_seq_len")
            if isinstance(length, int) and length > positions:
                if stage.get("position_extension"):
                    positions = length
                else:
                    problems.append(("context_exceeds_positions",
                                     f"stage {stage.get('name')} needs {length} positions, "
                                     f"the checkpoint has {positions}"))  # fmt: skip

    if problems:
        raise PreflightError(
            "; ".join(message for _, message in problems),
            codes=list(dict.fromkeys(code for code, _ in problems)),
        )
