"""Mixture-of-experts models on the reference backend, for real (SPEC §9 S4 and S6, §12.1).

A Mixtral-style model built from a blueprint, trained on a CPU, and then used as a
checkpoint to adapt. The run-loop rules themselves are tested with a scripted backend in
``test_run``. Skipped when the training libraries are not installed.
"""

import copy
import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")

from test_reference_backend import GATE, base, codes, pretrained, world  # noqa: E402, F401  (three are fixtures)

from llmframework.backends.reference import (  # noqa: E402
    UPCYCLE_TOLERANCE,
    ReferenceBackend,
    _expert_counts,
    _least_balanced,
    _libraries,
    _load,
    describe_directory,
    upcycle,
    upcycle_difference,
    upcycle_problem,
)
from llmframework.errors import BackendError  # noqa: E402
from llmframework.ingest import read_records  # noqa: E402
from llmframework.recipe import parse_recipe  # noqa: E402
from llmframework.record import read_record  # noqa: E402
from llmframework.run import run_recipe, run_stage  # noqa: E402

EXPERTS, TOP_K = 4, 2


class Watching(ReferenceBackend):
    """The reference backend, keeping what it reported at each step."""

    def __init__(self, **options):
        super().__init__(**options)
        self.reported = []

    def train(self, *args, **options):
        for event in super().train(*args, **options):
            if event.kind == "loss":
                self.reported.append(event.data)
            yield event


def moe_doc(world, **abort):
    doc = copy.deepcopy(world.scratch)
    doc["name"] = "tiny-moe-from-scratch"
    doc["init"]["blueprint"].update(family="moe", moe={"experts": EXPERTS, "top_k": TOP_K})
    doc["abort"].update({"min_router_entropy": 0.2, **abort})
    doc["stages"][0]["exit_gate"] = GATE + [{"metric": "router_entropy", "higher_is_better": True, "floor": 0.2}]
    return doc


def moe_run(world, out, doc=None, backend=None):
    backend = backend or ReferenceBackend(tokenizer=world.tokenizer_file, device="cpu")
    return run_stage(parse_recipe(doc or moe_doc(world)), "pretrain", backend=backend, manifest=world.cats,
                     data_root=world.cats_root, out_dir=world.root / out, eval_manifest=world.cats_eval,
                     eval_root=world.cats_eval_root)  # fmt: skip


def gate_of(result):
    return next(entry for entry in read_record(result.record) if entry["kind"] == "gate")


@pytest.fixture(scope="module")
def trained(world):
    """One mixture-of-experts model trained from scratch, shared by the tests that read it."""
    backend = Watching(tokenizer=world.tokenizer_file, device="cpu")
    return moe_run(world, "moe", backend=backend), backend.reported


def test_a_mixture_of_experts_model_is_built_from_the_blueprint_and_learns(world, trained):
    """P12, B9: the experts and the experts used per token are the blueprint's."""
    trained, _ = trained
    assert trained.status == "promoted" and trained.rollbacks == 0
    assert trained.losses[-1][1] < trained.losses[0][1]
    config = json.loads((trained.exported / "config.json").read_text(encoding="utf-8"))
    assert (config["model_type"], config["num_local_experts"], config["num_experts_per_tok"]) == ("mixtral", EXPERTS, TOP_K)
    assert describe_directory(trained.exported, "tiny-moe").family == "moe"


def test_every_step_reports_how_the_router_spread_its_tokens(trained):
    """S4, S6: one load per expert, counting each real token once per expert it was sent to."""
    _, reported = trained
    assert len(reported) == 24
    for step in reported:
        assert len(step["expert_load"]) == EXPERTS and sum(step["expert_load"]) == TOP_K * step["tokens"]


def test_evaluation_measures_router_balance_and_a_gate_can_hold_it(trained):
    """§11: ``router_entropy`` is a metric like any other; the loss reported is the language loss alone."""
    gate = gate_of(trained[0])
    for side in ("baseline", "candidate"):
        assert 0.2 < gate[side]["router_entropy"] <= 1.0
    assert gate["promoted"] and gate["candidate"]["eval_loss"] < gate["baseline"]["eval_loss"]


def test_a_router_that_is_never_balanced_enough_stops_the_run(world):
    """S3, S4 with a real router: a threshold no router meets, so every attempt is a collapse."""
    result = moe_run(world, "moe-strict", doc=moe_doc(world, min_router_entropy=0.99999, max_rollbacks=1))
    stopped = [entry for entry in read_record(result.record) if entry["kind"] == "guardrail"]
    assert (result.status, result.reason) == ("aborted", "router_collapse")
    assert [entry["reason"] for entry in stopped] == ["router_collapse", "router_collapse"] and result.exported is None


def test_a_mixture_of_experts_checkpoint_is_adapted_with_lora(world, trained):
    """P9, B9: the family is read from the checkpoint, and the merged result is still a mixture of experts."""
    # Exported again with a licence: what an output may be used for is its maker's to declare.
    released = world.root / "released" / "tiny-moe"
    info = ReferenceBackend(device="cpu").export(trained[0].checkpoint, released, license="apache-2.0")
    assert info.family == "moe"
    doc = {
        "spec": 1,
        "name": "tiny-moe-lora",
        "init": {"mode": "base", "checkpoint": "local/tiny-moe", "revision": info.revision,
                 "tokenizer_sha256": info.tokenizer_sha256, "seed": 3},  # fmt: skip
        "data": {"manifest": world.birds.id, "licenses": ["Apache-2.0"]},
        "budget": {"max_gpu_hours": 1},
        "abort": {"loss_spike_factor": 3.0, "on_nan": "abort", "min_router_entropy": 0.2},
        "stages": [{"name": "adapt", "kind": "pretrain", "method": "lora", "max_seq_len": 32, "exit_gate": GATE,
                    "params": {"batch_size": 8, "max_steps": 12, "checkpoint_every": 6, "learning_rate": 2.0e-2,
                               "lora_rank": 4, "lora_alpha": 8}}],  # fmt: skip
    }

    def run(out, doc=doc, path=released):
        backend = Watching(checkpoints={"local/tiny-moe": path}, device="cpu")
        result = run_stage(parse_recipe(doc), "adapt", backend=backend, manifest=world.birds, data_root=world.birds_root,
                           out_dir=world.root / out, eval_manifest=world.birds_eval, eval_root=world.birds_eval_root)  # fmt: skip
        return result, backend

    result, backend = run("moe-lora")
    assert result.status == "promoted" and all(len(step["expert_load"]) == EXPERTS for step in backend.reported)
    assert describe_directory(result.exported, "tiny-moe-birds").family == "moe"
    assert "router_entropy" in gate_of(result)["candidate"]

    unguarded = copy.deepcopy(doc)
    del unguarded["abort"]["min_router_entropy"]
    assert codes(run, "moe-lora-unguarded", unguarded) == {"missing_router_guardrail"}

    # S6: a mixture of experts whose router this backend has no way to read is not trained.
    hidden = world.root / "moe-hidden-router"
    shutil.copytree(released, hidden)
    config = json.loads((hidden / "config.json").read_text(encoding="utf-8"))
    del config["output_router_logits"]
    (hidden / "config.json").write_text(json.dumps(config), encoding="utf-8")
    other = copy.deepcopy(doc)
    other["init"]["revision"] = describe_directory(hidden, "local/tiny-moe").revision
    assert codes(run, "moe-hidden", other, hidden) == {"unsupported_stage"}


@pytest.mark.parametrize("params, code", [({"jitter": 0.1}, "unknown_param"), ({"router_aux_loss_coef": -1}, "invalid_param")])
def test_settings_of_the_experts_are_checked(world, params, code):
    """B1: a setting the backend would ignore is an error."""
    doc = moe_doc(world)
    doc["init"]["blueprint"]["moe"]["params"] = params
    assert codes(moe_run, world, "moe-refused", doc) == {code}


def test_expert_load_counts_real_tokens_only_and_the_worst_layer_is_the_one_reported():
    """S4: padding is not routed anywhere that matters, and one collapsed layer is a collapse."""
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    even = torch.tensor([[9.0, 8, 0, 0], [0, 0, 9, 8], [9.0, 0, 8, 0], [0, 9, 0, 8], [5, 5, 5, 5], [5, 5, 5, 5]])
    one = torch.tensor([[9.0, 8, 0, 0]] * 6)
    counts = _expert_counts(torch, (even, one), mask, (EXPERTS, TOP_K))
    assert counts.tolist() == [[2.0, 2.0, 2.0, 2.0], [4.0, 4.0, 0.0, 0.0]]
    assert _least_balanced(counts) == [4.0, 4.0, 0.0, 0.0]


# ------------------------------------------------------------------ a dense checkpoint converted (moe_upcycle)

ACK = "architecture-change"


def upcycle_doc(base, **transform):
    """The LoRA recipe for the dense checkpoint, turned into: convert it, then train it in full."""
    doc = copy.deepcopy(base.recipe)
    doc["name"] = "tiny-cats-upcycled"
    doc["init"]["transforms"] = [{"kind": "moe_upcycle", "experts": EXPERTS, "top_k": TOP_K, "acknowledge": ACK, **transform}]
    doc["abort"]["min_router_entropy"] = 0.2
    doc["stages"][0].update(method="full", exit_gate=GATE + [{"metric": "router_entropy", "higher_is_better": True, "floor": 0.2}],
                            params={"batch_size": 8, "max_steps": 12, "checkpoint_every": 6, "learning_rate": 3.0e-3})  # fmt: skip
    return doc


def upcycle_run(world, base, out, doc=None, path=None, recipe=False):
    backend = Watching(checkpoints={"local/tiny-cats": path or base.path}, device="cpu")
    options = dict(backend=backend, manifest=world.birds, data_root=world.birds_root, out_dir=world.root / out,
                   eval_manifest=world.birds_eval, eval_root=world.birds_eval_root)  # fmt: skip
    parsed = parse_recipe(doc or upcycle_doc(base))
    return (run_recipe(parsed, **options) if recipe else run_stage(parsed, "sft", **options)), backend


def test_the_converted_model_computes_what_the_dense_one_did(base):
    """§3.1: every expert is the dense MLP, so nothing changes until training tells them apart."""
    torch_, transformers, _ = _libraries()
    dense = _load(transformers, base.path)
    model = upcycle(torch_, transformers, dense, experts=EXPERTS, top_k=TOP_K, router_aux_loss_coef=0.001, seed=3)
    assert (model.config.model_type, model.config.num_local_experts, model.config.num_experts_per_tok) == ("mixtral", EXPERTS, TOP_K)
    assert upcycle_difference(torch_, dense, model, seed=3) < 1.0e-5 < UPCYCLE_TOLERANCE
    weights, old = model.state_dict(), dense.state_dict()
    experts = weights["model.layers.0.mlp.experts.gate_up_proj"]
    assert all(torch.equal(experts[0], experts[index]) for index in range(1, EXPERTS))
    assert torch.equal(experts[0], torch.cat([old["model.layers.0.mlp.gate_proj.weight"], old["model.layers.0.mlp.up_proj.weight"]]))
    assert torch.equal(weights["lm_head.weight"], old["lm_head.weight"])
    again = upcycle(torch_, transformers, dense, experts=EXPERTS, top_k=TOP_K, router_aux_loss_coef=0.001, seed=3)
    assert torch.equal(again.state_dict()["model.layers.0.mlp.gate.weight"], weights["model.layers.0.mlp.gate.weight"]), "P10"

    # A conversion that changed what the model computes is caught by the same measure.
    with torch.no_grad():
        model.model.layers[1].mlp.experts.down_proj[2].mul_(1.5)
    assert upcycle_difference(torch_, dense, model, seed=3) > UPCYCLE_TOLERANCE


def test_a_dense_checkpoint_is_converted_trained_and_promoted_as_a_mixture_of_experts(world, base):
    """§3.1, S6: the run starts where the dense model was, and ends with experts that differ."""
    result, backend = upcycle_run(world, base, "upcycled")
    assert result.status == "promoted" and all(len(step["expert_load"]) == EXPERTS for step in backend.reported)
    info = describe_directory(result.exported, "tiny-cats-moe")
    assert info.family == "moe" and info.vocab_size == base.described.vocab_size

    gate = next(entry for entry in read_record(result.record) if entry["kind"] == "gate")
    dense = ReferenceBackend(checkpoints={"local/tiny-cats": base.path}, device="cpu")
    plain = parse_recipe(base.recipe)
    before = dense.evaluate(plain, plain.stage("sft"), None, read_records(world.birds_eval, world.birds_eval_root))
    assert gate["baseline"]["eval_loss"] == pytest.approx(before["eval_loss"], abs=1.0e-4), "step 0 is the dense model"
    assert gate["candidate"]["eval_loss"] < gate["baseline"]["eval_loss"]

    _, transformers, _ = _libraries()
    experts = _load(transformers, result.exported).state_dict()["model.layers.0.mlp.experts.gate_up_proj"]
    assert not torch.equal(experts[0], experts[1]), "training told the experts apart"
    rendered = json.loads(next((world.root / "upcycled" / "config").glob("*.json")).read_text(encoding="utf-8"))
    assert "mixtral" in json.dumps(rendered), "the record of what ran names the conversion"


def test_a_later_stage_adapts_the_converted_model_without_converting_it_again(world, base):
    """B9: the transform is applied to the recipe's checkpoint, once."""
    doc = upcycle_doc(base)
    doc["stages"].append({**copy.deepcopy(base.recipe["stages"][0]), "name": "tune"})
    doc["stages"][1]["params"].update(max_steps=6, checkpoint_every=6, lora_targets=["q_proj", "v_proj"])
    doc["stages"][1]["exit_gate"] = [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.05}]
    result, _ = upcycle_run(world, base, "upcycled-then-tuned", doc=doc, recipe=True)
    assert result.complete and [stage.status for stage in result.stages] == ["promoted", "promoted"]
    assert describe_directory(result.checkpoint, "tuned").family == "moe"


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda doc: doc["stages"][0].update(method="lora"), {"unsupported_stage"}),
        (lambda doc: doc["abort"].pop("min_router_entropy"), {"missing_router_guardrail"}),
        (lambda doc: doc["init"]["transforms"][0].update(top_k=5), {"invalid_param"}),
        (lambda doc: doc["init"]["transforms"][0].update(experts=1, top_k=1), {"invalid_param"}),
        (lambda doc: doc["init"]["transforms"][0].update(router_aux_loss_coef="high"), {"invalid_param"}),
        (lambda doc: doc["init"]["transforms"][0].update(noise=0.1), {"unknown_param"}),
        (lambda doc: doc["init"]["transforms"].append({"kind": "depth_upscale", "acknowledge": ACK}), {"backend_cannot:depth_upscale"}),
    ],
)
def test_a_conversion_that_cannot_be_done_as_written_is_refused_before_any_compute(world, base, change, expected):
    """B1, S6: nothing is converted, let alone trained."""
    doc = upcycle_doc(base)
    change(doc)
    assert codes(upcycle_run, world, base, "upcycle-refused", doc) == expected


def test_only_architectures_with_a_counterpart_are_converted(world, base):
    """§3.1: a model with nowhere to put its weights is refused by name, not converted approximately."""
    assert upcycle_problem({"model_type": "llama"}) is None and upcycle_problem({"model_type": "mistral"}) is None
    assert "gpt2" in upcycle_problem({"model_type": "gpt2"})
    assert "mlp_bias" in upcycle_problem({"model_type": "llama", "mlp_bias": True})
    other = world.root / "not-llama"
    shutil.copytree(base.path, other)
    config = json.loads((other / "config.json").read_text(encoding="utf-8"))
    (other / "config.json").write_text(json.dumps({**config, "model_type": "olmo2"}), encoding="utf-8")
    doc = upcycle_doc(base)
    doc["init"]["revision"] = describe_directory(other, "local/tiny-cats").revision
    assert codes(upcycle_run, world, base, "upcycle-olmo", doc, other) == {"unsupported_transform"}


def test_a_conversion_that_changes_the_model_is_not_trained(world, base, monkeypatch):
    """§3.1: the check is made on the model about to be trained, every time one is built."""
    from llmframework.backends import reference

    real = reference.upcycle

    def damaged(*args, **options):
        model = real(*args, **options)
        with torch.no_grad():
            model.model.layers[0].mlp.experts.down_proj.mul_(1.2)
        return model

    monkeypatch.setattr(reference, "upcycle", damaged)
    with pytest.raises(BackendError, match="differ") as caught:
        upcycle_run(world, base, "upcycle-damaged")
    assert caught.value.codes == ("upcycle_mismatch",)
    assert not list((world.root / "upcycle-damaged").glob("checkpoints/*"))
