"""MatMul-free models (SPEC §3.4, Q1–Q5): ternary weights, 8-bit inputs and a recurrent
unit in place of attention, as a third family beside ``dense`` and ``moe``.

The model is this project's own, in plain PyTorch, so everything here runs on a CPU. The
kernels of the authors' package (``mmfreelm``) need a CUDA GPU: what is tested of them
is that they are chosen only where they work. Skipped without the training libraries.
"""

import copy
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")

from test_reference_backend import GATE, codes, scratch_run, world  # noqa: E402, F401  (world is a fixture)

from llmframework import template  # noqa: E402
from llmframework.backends import matmulfree  # noqa: E402
from llmframework.backends.llamafactory import LlamaFactoryBackend  # noqa: E402
from llmframework.backends.reference import ReferenceBackend, describe_directory  # noqa: E402
from llmframework.cli import choose_backend, main  # noqa: E402
from llmframework.errors import RecipeError  # noqa: E402
from llmframework.recipe import CheckpointInfo, TokenizerInfo, parse_recipe  # noqa: E402
from llmframework.run import run_stage  # noqa: E402


def tiny(**changes):
    settings = {"vocab_size": 97, "hidden_size": 32, "num_hidden_layers": 2, "max_position_embeddings": 64, "intermediate_size": 48}
    return matmulfree.HGRNBitConfig(**{**settings, **changes})


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return matmulfree.HGRNBitForCausalLM(tiny()).eval()


@pytest.fixture(scope="module")
def ids():
    return torch.randint(0, 97, (2, 20), generator=torch.Generator().manual_seed(1))


# ------------------------------------------------------------------- Q1: the layers


def test_weights_are_computed_with_as_three_values_and_inputs_as_256_levels():
    weight = torch.randn(40, 30, generator=torch.Generator().manual_seed(2))
    ternary = matmulfree.quantise_weight(weight)
    size = weight.abs().mean()
    assert sorted({round(value, 4) for value in (ternary / size).flatten().tolist()}) == [-1.0, 0.0, 1.0]

    values = torch.tensor([[0.5, -0.5, 1.5, 2.5, -2.5, 127.0]])
    assert matmulfree.quantise_input(values).tolist() == [[1.0, -1.0, 2.0, 3.0, -3.0, 127.0]], "halves round away from zero"
    row = torch.randn(3, 50, generator=torch.Generator().manual_seed(3))
    levels = matmulfree.quantise_input(row) * 127.0 / row.abs().amax(-1, keepdim=True)
    assert torch.allclose(levels, levels.round(), atol=1e-4) and levels.abs().max() <= 127.0


def test_a_layer_stores_full_precision_weights_and_trains_them_through_the_rounding():
    """The straight-through estimator: what is computed with is ternary, what is stored and
    updated is not, and the gradient is the one an unrounded layer would get."""
    torch.manual_seed(4)
    layer = matmulfree.BitLinear(16, 8)
    x = torch.randn(5, 16)
    layer(x).sum().backward()
    assert len(layer.weight.unique()) > 3 and layer.weight.grad.abs().sum() > 0 and layer.norm.weight.grad is not None
    assert [name for name, _ in layer.named_parameters()] == ["weight", "norm.weight"], "no bias"
    by_hand = torch.nn.functional.linear(matmulfree.quantise_input(layer.norm(x)), matmulfree.quantise_weight(layer.weight))
    assert torch.allclose(layer(x), by_hand, atol=1e-6)


def test_the_recurrence_is_the_one_stepping_gives_and_so_is_its_gradient():
    generator = torch.Generator().manual_seed(5)
    decay = torch.rand(2, 37, 5, dtype=torch.double, generator=generator).requires_grad_()
    taken = torch.randn(2, 37, 5, dtype=torch.double, generator=generator).requires_grad_()
    start = torch.randn(2, 5, dtype=torch.double, generator=generator).requires_grad_()

    def stepping(decay, taken, start):
        state, states = start, []
        for position in range(taken.shape[1]):
            state = decay[:, position] * state + taken[:, position]
            states.append(state)
        return torch.stack(states, dim=1)

    assert torch.allclose(matmulfree.recurrence(decay, taken, start), stepping(decay, taken, start), atol=1e-12)
    assert torch.allclose(matmulfree.recurrence(decay, taken), stepping(decay, taken, torch.zeros_like(start)), atol=1e-12)
    assert torch.autograd.gradcheck(matmulfree.recurrence, (decay, taken, start))
    one = matmulfree.recurrence(decay[:, :1], taken[:, :1], start)  # a single token, as when text is continued
    assert torch.allclose(one[:, 0], decay[:, 0] * start + taken[:, 0])


def test_the_width_of_the_mlp_follows_the_released_models():
    assert matmulfree.intermediate_size(1024, 4) == 2816 and matmulfree.intermediate_size(2048, 4) == 5632


# -------------------------------------------------------------------- Q1: the model


def test_the_parameters_have_the_names_and_shapes_of_the_released_models(model):
    """What makes a checkpoint of one implementation load in the other."""
    shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    block = {
        "attn_norm.weight": (32,), "mlp_norm.weight": (32,), "attn.g_norm.weight": (32,),
        **{f"attn.{name}_proj.weight": (32, 32) for name in "ifgo"}, **{f"attn.{name}_proj.norm.weight": (32,) for name in "ifgo"},
        "mlp.gate_proj.weight": (96, 32), "mlp.gate_proj.norm.weight": (32,),
        "mlp.down_proj.weight": (32, 48), "mlp.down_proj.norm.weight": (48,),
    }  # fmt: skip
    expected = {
        "model.embeddings.weight": (97, 32), "model.lower_bounds": (2, 32), "model.norm.weight": (32,),
        "lm_head.weight": (97, 32), "lm_head.norm.weight": (32,),
        **{f"model.layers.{layer}.{name}": shape for layer in range(2) for name, shape in block.items()},
    }  # fmt: skip
    assert shapes == expected
    assert model.config.model_type == "hgrn_bit" and model.config.to_dict()["attn_mode"] == "fused_recurrent"


def test_a_token_is_predicted_from_the_tokens_before_it_only(model, ids):
    logits = model(input_ids=ids).logits
    changed = ids.clone()
    changed[:, 10] = (changed[:, 10] + 1) % 97
    after = model(input_ids=changed).logits
    assert torch.equal(logits[:, :10], after[:, :10]) and not torch.allclose(logits[:, 10:], after[:, 10:])


def test_reading_on_from_a_state_is_the_same_as_reading_it_all(model, ids):
    whole = model(input_ids=ids).logits
    first = model(input_ids=ids[:, :12], use_cache=True)
    assert len(first.past_key_values) == 2 and first.past_key_values[0].shape == (2, 32)
    rest = model(input_ids=ids[:, 12:], past_key_values=first.past_key_values)
    assert torch.allclose(rest.logits, whole[:, 12:], atol=1e-5)
    continued = model.continue_text(ids[:, :5], max_new_tokens=4)
    assert continued.shape == (2, 9) and torch.equal(continued[:, :5], ids[:, :5])
    assert torch.equal(continued[:, 5], whole[:, :5][:, -1].argmax(-1)), "the likeliest next token"


def test_the_loss_scores_each_token_against_the_one_after_it_and_every_weight_gets_a_gradient(ids):
    torch.manual_seed(6)
    model = matmulfree.HGRNBitForCausalLM(tiny()).train()
    labels = ids.clone()
    labels[:, 15:] = -100  # padding is not scored
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
    by_hand = torch.nn.functional.cross_entropy(output.logits[:, :14].reshape(-1, 97), ids[:, 1:15].reshape(-1))
    assert torch.allclose(output.loss, by_hand, atol=1e-5) and output.past_key_values is None
    output.loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_a_saved_model_loads_as_the_same_model(model, ids, tmp_path):
    model.save_pretrained(str(tmp_path / "saved"))
    assert matmulfree.is_matmulfree(tmp_path / "saved") and not matmulfree.is_matmulfree(tmp_path)
    again = matmulfree.load_model(tmp_path / "saved").eval()
    assert torch.equal(again(input_ids=ids).logits, model(input_ids=ids).logits)
    assert describe_directory.__module__ and json.loads((tmp_path / "saved" / "config.json").read_text())["architectures"] == ["HGRNBitForCausalLM"]


def test_what_this_implementation_cannot_run_is_said():
    assert matmulfree.config_problem(tiny().to_dict()) is None
    for change in ({"use_short_conv": True}, {"expand_ratio": 2}, {"tie_word_embeddings": True}):
        assert "not supported" in matmulfree.config_problem(change) or "quantised" in matmulfree.config_problem(change)
    with pytest.raises(ValueError, match="use_short_conv"):
        matmulfree.HGRNBitForCausalLM(tiny(use_short_conv=True))


# ------------------------------------------------- Q4: whose kernels run the model


@pytest.fixture
def forget_upstream(monkeypatch):
    monkeypatch.setattr(matmulfree, "_UPSTREAM", None)
    for name in [name for name in sys.modules if name == "mmfreelm" or name.startswith("mmfreelm.")]:
        monkeypatch.delitem(sys.modules, name)


def test_on_a_cpu_the_models_own_code_runs_it_and_says_why(forget_upstream):
    assert matmulfree.kernels("llmframework", "cuda") == ("llmframework", None), "asked for: no reason to give"
    name, why = matmulfree.kernels("auto", "cpu")
    assert name == "llmframework" and "not on a CUDA GPU" in why
    with pytest.raises(ValueError, match="cannot be used: the run is not on a CUDA GPU"):
        matmulfree.kernels("mmfreelm", "cpu")
    with pytest.raises(ValueError, match="auto, llmframework, mmfreelm"):
        matmulfree.kernels("fastest")


def test_their_package_is_used_only_if_it_loads_and_a_trial_step_works(forget_upstream, monkeypatch):
    """Their package needs Triton and a GPU, and may not suit the libraries installed: each
    way it can fail leaves this project's own code in charge, with the reason."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert matmulfree.kernels("auto", "cuda") == ("llmframework", "it is not installed") or "could not be loaded" in matmulfree.kernels("auto", "cuda")[1]

    # Installed, but its import fails (no Triton, say).
    monkeypatch.setattr(matmulfree, "_UPSTREAM", None)
    broken = types.ModuleType("mmfreelm")
    broken.__path__ = []  # a package whose `models` cannot be imported
    monkeypatch.setitem(sys.modules, "mmfreelm", broken)
    name, why = matmulfree.kernels("auto", "cuda")
    assert name == "llmframework" and why.startswith("it could not be loaded (")

    # It imports, but its kernels cannot run: here because there is no GPU to run them on.
    monkeypatch.setattr(matmulfree, "_UPSTREAM", None)
    models = types.ModuleType("mmfreelm.models")
    models.HGRNBitForCausalLM = matmulfree.HGRNBitForCausalLM
    monkeypatch.setitem(sys.modules, "mmfreelm.models", models)
    name, why = matmulfree.kernels("auto", "cuda")
    assert name == "llmframework" and why.startswith("its kernels did not run here (")
    with pytest.raises(ValueError, match="the mmfreelm kernels cannot be used: its kernels did not run here"):
        matmulfree.kernels("mmfreelm", "cuda")


def test_where_their_kernels_work_their_model_is_used_with_this_projects_loss(forget_upstream, monkeypatch, ids):
    """Stood in for by this project's model with ``.cuda()`` made a no-op: the choice, the
    class that is built and the loss it reports are what is tested, not their kernels."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *_, **__: self)
    arange = torch.arange
    monkeypatch.setattr(torch, "arange", lambda *args, device=None, **more: arange(*args, **more))

    class Theirs(matmulfree.HGRNBitForCausalLM):
        def forward(self, input_ids=None, attention_mask=None, labels=None, **more):
            assert labels is None, "their own loss is never asked for"
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, **more)

    package, models = types.ModuleType("mmfreelm"), types.ModuleType("mmfreelm.models")
    package.__path__, models.HGRNBitForCausalLM = [], Theirs
    monkeypatch.setitem(sys.modules, "mmfreelm", package)
    monkeypatch.setitem(sys.modules, "mmfreelm.models", models)
    assert matmulfree.kernels("auto", "cuda") == ("mmfreelm", None) and matmulfree.kernels("mmfreelm") == ("mmfreelm", None)
    assert matmulfree.kernels("auto", "cpu")[0] == "llmframework", "their kernels cannot run on a CPU"
    fast = matmulfree.new_model(tiny().to_diff_dict(), "mmfreelm")
    assert isinstance(fast, Theirs) and type(fast).__name__ == "HGRNBitForCausalLM"
    output = fast(input_ids=ids, labels=ids)
    assert torch.allclose(output.loss, matmulfree.next_token_loss(output.logits, ids))


# ----------------------------------------------------------- Q2, Q3: recipes and runs


def ternary_doc(world, **params):
    doc = copy.deepcopy(world.scratch)
    doc["name"] = "tiny-matmulfree"
    doc["init"]["blueprint"].update(family="matmulfree", n_heads=1)
    doc["stages"][0]["params"].update(params)
    return doc


@pytest.fixture(scope="module")
def trained(world):
    return scratch_run(world, "matmulfree", doc=ternary_doc(world))


def test_a_blueprint_may_ask_for_a_matmulfree_model(world):
    assert parse_recipe(ternary_doc(world)).init["blueprint"]["family"] == "matmulfree"
    wrong = ternary_doc(world)
    wrong["init"]["blueprint"]["family"] = "ternary"
    with pytest.raises(RecipeError) as refused:
        parse_recipe(wrong)
    assert "invalid_blueprint" in refused.value.codes


def test_a_matmulfree_model_is_built_from_the_blueprint_and_learns(world, trained):
    assert trained.status == "promoted" and trained.rollbacks == 0
    assert trained.losses[-1][1] < trained.losses[0][1]
    config = json.loads((trained.exported / "config.json").read_text(encoding="utf-8"))
    assert (config["model_type"], config["hidden_size"], config["num_hidden_layers"], config["vocab_size"]) == ("hgrn_bit", 32, 2, world.vocab)
    assert config["intermediate_size"] == 256 and config["max_position_embeddings"] == 32
    assert describe_directory(trained.exported, "tiny-matmulfree").family == "matmulfree"


def test_the_run_says_whose_code_trained_the_model(world, trained):
    (rendered,) = (world.root / "matmulfree").rglob("pretrain.reference.json")
    model = json.loads(rendered.read_text(encoding="utf-8"))["model"]
    assert model["architecture"] == "hgrn_bit" and model["kernels"] == "llmframework"
    assert model["kernels_note"].startswith("mmfreelm is not used: ")
    assert "matmulfree_kernels" not in json.loads(rendered.read_text(encoding="utf-8"))


@pytest.mark.parametrize("change, expected", [
    ({"method": "lora"}, "unsupported_stage"),
    ({"params": {"matmulfree_kernels": "fastest"}}, "invalid_param"),
    ({"params": {"matmulfree_kernels": "mmfreelm"}}, "backend_unavailable"),
])  # fmt: skip
def test_what_a_matmulfree_model_cannot_be_trained_with_is_refused_before_training(world, change, expected):
    doc = ternary_doc(world)
    doc["stages"][0].update({key: value for key, value in change.items() if key != "params"})
    doc["stages"][0]["params"].update(change.get("params", {}))
    assert expected in codes(scratch_run, world, f"refused-{expected}", doc=doc)


def test_the_output_layer_cannot_be_tied_to_the_embeddings(world):
    doc = ternary_doc(world)
    doc["init"]["blueprint"]["params"] = {"tie_word_embeddings": True}
    assert "unsupported_stage" in codes(scratch_run, world, "refused-tied", doc=doc)


def test_a_matmulfree_checkpoint_is_adapted_in_full_and_never_with_an_adapter(world, trained):
    released = world.root / "released" / "tiny-matmulfree"
    info = ReferenceBackend(device="cpu").export(trained.checkpoint, released, license="apache-2.0")
    assert info.family == "matmulfree"
    doc = {
        "spec": 1,
        "name": "tiny-matmulfree-birds",
        "init": {"mode": "base", "checkpoint": "local/tiny-matmulfree", "revision": info.revision,
                 "tokenizer_sha256": info.tokenizer_sha256, "seed": 3},  # fmt: skip
        "data": {"manifest": world.birds.id, "licenses": ["Apache-2.0"]},
        "budget": {"max_gpu_hours": 1},
        "abort": {"loss_spike_factor": 3.0, "on_nan": "abort"},
        "stages": [{"name": "sft", "kind": "sft", "method": "full", "max_seq_len": 32, "exit_gate": GATE,
                    "params": {"batch_size": 8, "max_steps": 16, "checkpoint_every": 8, "learning_rate": 1.0e-2}}],  # fmt: skip
    }

    def adapt(out, doc):
        backend = ReferenceBackend(checkpoints={"local/tiny-matmulfree": released}, device="cpu")
        return run_stage(parse_recipe(doc), "sft", backend=backend, manifest=world.birds, data_root=world.birds_root,
                         out_dir=world.root / out, eval_manifest=world.birds_eval, eval_root=world.birds_eval_root)  # fmt: skip

    result = adapt("matmulfree-birds", doc)
    assert result.status == "promoted" and result.losses[-1][1] < result.losses[0][1]
    assert describe_directory(result.exported, "tuned").family == "matmulfree"
    with_adapter = copy.deepcopy(doc)
    with_adapter["stages"][0]["method"] = "lora"
    assert "unsupported_stage" in codes(adapt, "matmulfree-lora", with_adapter)


def test_the_reference_backend_is_chosen_for_a_matmulfree_model_even_with_a_gpu(world):
    capabilities = {"reference": ReferenceBackend(device="cpu").capabilities(), "llamafactory": LlamaFactoryBackend.capabilities(None)}
    assert "matmulfree" in capabilities["reference"] and "matmulfree" not in capabilities["llamafactory"]
    recipe = parse_recipe(ternary_doc(world))
    assert choose_backend(recipe, "pretrain", None, capabilities, gpu=True) == "reference"
    dense = parse_recipe(world.scratch)
    assert choose_backend(dense, "pretrain", "matmulfree", capabilities, gpu=True) == "reference", "its family is the blueprint's"


# ------------------------------------------------------------- Q5: the recipe command


def folder(kind, name="data", records=4000):
    return template.DataFolder(__import__("pathlib").Path(name), str(len(name)) * 64, kind, records, ("MIT",))


def test_the_recipe_command_writes_a_matmulfree_recipe_with_its_own_settings():
    recipe = template.build([folder("conversation", "chats"), folder("text", "docs")], tokenizer=TokenizerInfo("4" * 64, 32000),
                            matmulfree=True, n_heads=8)  # fmt: skip
    blueprint = recipe["init"]["blueprint"]
    assert (blueprint["family"], blueprint["n_heads"]) == ("matmulfree", 1), "no attention, so no heads to count"
    assert recipe["init"]["schedule"]["peak_lr"] == template.MATMULFREE_PEAK_LR == 4.0e-3
    assert [(stage["kind"], stage["method"]) for stage in recipe["stages"]] == [("pretrain", "full"), ("sft", "full")]
    assert recipe["stages"][1]["params"]["learning_rate"] == template.MATMULFREE_ADAPT_LR
    assert "min_router_entropy" not in recipe["abort"]


def test_a_matmulfree_checkpoint_is_recognised_and_trained_in_full():
    checkpoint = CheckpointInfo("ridger/MMfreeLM-370M", "1" * 40, "2" * 64, 32000, "matmulfree", "3" * 64, "apache-2.0", 2048)
    recipe = template.build([folder("conversation")], checkpoint=checkpoint, method="lora")
    (stage,) = recipe["stages"]
    assert (stage["method"], stage["params"]["learning_rate"]) == ("full", 4.0e-4) and recipe["name"] == "MMfreeLM-370M-tuned"
    with pytest.raises(ValueError, match="--matmulfree is for a new model"):
        template.build([folder("text")], checkpoint=checkpoint, matmulfree=True)


def test_what_cannot_go_with_a_matmulfree_model_is_refused():
    tokenizer = TokenizerInfo("4" * 64, 32000)
    with pytest.raises(ValueError, match="cannot be a mixture of experts"):
        template.build([folder("text")], tokenizer=tokenizer, matmulfree=True, moe=4)
    with pytest.raises(ValueError, match="a dpo stage runs on LLaMA-Factory"):
        template.build([folder("text"), folder("preference", "pairs")], tokenizer=tokenizer, matmulfree=True)


def test_the_command_takes_the_option_and_says_what_it_wrote(world, tmp_path, capsys):
    out = tmp_path / "recipe.yaml"
    assert main(["recipe", "--data", str(world.cats_root), "--eval", str(world.cats_eval_root), "--tokenizer", str(world.tokenizer_file),
                 "--matmulfree", "--d-model", "32", "--n-layers", "2", "--max-seq-len", "32", "--out", str(out)]) == 0  # fmt: skip
    assert "a MatMul-free model (ternary weights, trained in full)" in capsys.readouterr().out
    written = out.read_text(encoding="utf-8")
    assert "family: matmulfree" in written and "method: full" in written and "peak_lr: 0.004" in written
