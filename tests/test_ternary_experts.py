"""Ternary routed experts added to a dense checkpoint (SPEC §3.5, X1–X6).

A dense model keeps everything it has in full precision; each layer gets a router and
experts of its MLP's shape whose weights are ternary. Tested on models small enough for
a CPU: the layer itself, each architecture it is declared for, the reference backend
converting, training and exporting one, and the packed form for running. Skipped
without the training libraries.
"""

import copy
import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")

from test_moe import Watching  # noqa: E402
from test_reference_backend import GATE, base, codes, pretrained, world  # noqa: E402, F401  (three are fixtures)

from llmframework import template  # noqa: E402
from llmframework.backends import matmulfree, reference  # noqa: E402
from llmframework.backends import ternary_experts as te  # noqa: E402
from llmframework.backends.llamafactory import LlamaFactoryBackend  # noqa: E402
from llmframework.backends.reference import ReferenceBackend, _libraries, _load, describe_directory  # noqa: E402
from llmframework.cli import choose_backend, main  # noqa: E402
from llmframework.errors import BackendError, RecipeError  # noqa: E402
from llmframework.ingest import read_records  # noqa: E402
from llmframework.recipe import CheckpointInfo, TokenizerInfo, parse_recipe  # noqa: E402
from llmframework.record import read_record  # noqa: E402
from llmframework.run import run_recipe, run_stage  # noqa: E402

ACK = "architecture-change"
EXPERTS = 4


def tiny(kind="llama", **changes):
    """A two-layer model of an architecture, with random weights."""
    from transformers import AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    settings = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                    num_key_value_heads=2, max_position_embeddings=32, head_dim=16, pad_token_id=0, bos_token_id=1,
                    eos_token_id=2)  # fmt: skip
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(CONFIG_MAPPING[kind](**{**settings, **changes})).eval()


@pytest.fixture(scope="module")
def ids():
    return torch.randint(3, 64, (2, 9), generator=torch.Generator().manual_seed(1))


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


# ------------------------------------------------------------------- X1: the layer


def test_an_expert_computes_with_ternary_weights_and_8_bit_inputs_and_trains_full_precision_ones():
    torch.manual_seed(2)
    layer = te.TernaryLinear(16, 8)
    x = torch.randn(5, 16)
    by_hand = torch.nn.functional.linear(matmulfree.quantise_input(x), matmulfree.quantise_weight(layer.weight))
    assert torch.allclose(layer(x), by_hand, atol=1e-6), "no bias, and no normalisation of its own"
    layer(x).sum().backward()
    assert [name for name, _ in layer.named_parameters()] == ["weight"] and len(layer.weight.unique()) > 3
    assert layer.weight.grad.abs().sum() > 0, "the gradient passes through the rounding"


def test_a_token_goes_through_the_models_own_mlp_and_the_experts_its_router_chose(ids):
    model = te.add_experts(tiny(), experts=EXPERTS, top_k=2, init="copy", seed=3).eval()
    routed = model.base.model.layers[0].mlp
    x = torch.randn(1, 6, 32, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        out = routed(x)
        share = routed.router(x[0]).softmax(-1)
        assert torch.equal(routed.logits, routed.router(x[0])) and routed.logits.shape == (6, EXPERTS)
        for position in range(6):
            chosen = share[position].topk(2).indices
            by_hand = routed.shared(x[0, position]) + sum(share[position, index] * routed.experts[index](x[0, position : position + 1])[0]
                                                          for index in chosen)  # fmt: skip
            assert torch.allclose(out[0, position], by_hand, atol=1e-5)
    assert float(share.topk(2).values.sum(-1).max()) < 1.0, "an expert's weight is its share over all experts"


def test_the_two_ways_the_experts_start(ids):
    """X2: both copy the layer's MLP; ``zero`` then silences each expert, so nothing changes yet."""
    dense = tiny()
    before, old = logits(dense, ids), {name: value.clone() for name, value in dense.state_dict().items()}
    model = te.add_experts(dense, experts=EXPERTS, init="zero", seed=3)
    assert torch.equal(logits(model, ids), before), "exactly the dense model"
    weights = model.state_dict()
    for name, value in old.items():  # everything the dense model had is still there, under the same names
        assert torch.equal(weights["base." + name.replace(".mlp.", ".mlp.shared.")], value), name
    for part in ("gate_proj", "up_proj"):
        assert torch.equal(weights[f"base.model.layers.1.mlp.experts.2.{part}.weight"], old[f"model.layers.1.mlp.{part}.weight"])
    assert not weights["base.model.layers.1.mlp.experts.2.down_proj.weight"].any()
    assert weights["base.model.layers.0.mlp.router.weight"].shape == (EXPERTS, 32)

    copied = te.add_experts(tiny(), experts=EXPERTS, init="copy", seed=3)
    assert torch.equal(copied.state_dict()["base.model.layers.1.mlp.experts.2.down_proj.weight"], old["model.layers.1.mlp.down_proj.weight"])
    assert not torch.allclose(logits(copied, ids), before), "a ternary copy of every MLP is added to it: not the dense model"
    assert torch.equal(copied.state_dict()["base.model.layers.0.mlp.router.weight"], weights["base.model.layers.0.mlp.router.weight"]), "P10"
    other = te.add_experts(tiny(), experts=EXPERTS, seed=4)
    assert not torch.equal(other.state_dict()["base.model.layers.0.mlp.router.weight"], weights["base.model.layers.0.mlp.router.weight"])
    with pytest.raises(ValueError, match="copy, zero"):
        te.add_experts(tiny(), experts=EXPERTS, init="random")


def test_the_balance_term_is_one_for_an_even_load_and_grows_as_the_load_gathers():
    even = torch.zeros(8, 4)
    even[torch.arange(8), torch.arange(8) % 4] = 0.01  # every expert is first choice for two tokens
    assert float(te.balance_loss([even], None, 1)) == pytest.approx(1.0, abs=1e-3)
    gathered = torch.zeros(8, 4)
    gathered[:, 2] = 20.0
    assert float(te.balance_loss([gathered], None, 1)) == pytest.approx(4.0, abs=1e-3), "everything to one of four experts"
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
    mixed = torch.cat([even[:4], gathered[4:]])
    assert float(te.balance_loss([mixed], mask, 1)) == pytest.approx(1.0, abs=1e-3), "padding is not counted"
    assert float(te.balance_loss([even, gathered], None, 1)) == pytest.approx(2.5, abs=1e-3), "the layers are averaged"


def test_the_loss_is_the_language_loss_and_the_balance_term_and_the_routers_can_be_read(ids):
    model = te.add_experts(tiny(), experts=EXPERTS, router_aux_loss_coef=0.5, seed=3)
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids, output_router_logits=True)
    assert len(output.router_logits) == 2 and output.router_logits[0].shape == (18, EXPERTS)
    assert float(output.loss.detach()) == pytest.approx(float(matmulfree.next_token_loss(output.logits, ids).detach()) + 0.5 * float(output.aux_loss.detach()), abs=1e-5)
    assert model(input_ids=ids).router_logits is None and model(input_ids=ids).loss is None
    assert reference._routing(model) == (EXPERTS, 1), "the backend watches it as it watches any mixture of experts"
    output.loss.backward()
    assert model.base.model.layers[0].mlp.router.weight.grad.abs().sum() > 0, "with one expert a token the router still learns"


def test_only_the_routers_and_experts_are_trained_when_asked(ids):
    model = te.add_experts(tiny(), experts=EXPERTS, seed=3)
    total = sum(parameter.numel() for parameter in model.parameters())
    added = EXPERTS * 3 * 32 * 64 * 2 + 2 * EXPERTS * 32
    assert te.train_only_experts(model) == added < total
    trained = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trained and all(".mlp.router." in name or ".mlp.experts." in name for name in trained)
    assert not any(".mlp.shared." in name or "self_attn" in name or "embed" in name for name in trained)


# -------------------------------------------------------------- X3: architectures


@pytest.mark.parametrize("kind", te.SUPPORTED)
def test_every_architecture_it_is_declared_for_takes_experts_and_saves_and_loads(kind, ids, tmp_path):
    dense = tiny(kind)
    tied = dense.get_output_embeddings().weight is dense.get_input_embeddings().weight
    before = logits(dense, ids)
    assert te.config_problem(dense.config.to_dict()) is None
    model = te.add_experts(dense, experts=EXPERTS, init="zero", seed=3).eval()
    assert torch.equal(logits(model, ids), before)
    with torch.no_grad():  # move an expert, so that what is saved is not the dense model
        model.base.model.layers[0].mlp.experts[1].down_proj.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(5))
    moved = logits(model, ids)
    model.save_pretrained(str(tmp_path))
    assert te.is_ternary_experts(tmp_path) and not matmulfree.is_matmulfree(tmp_path)
    again = te.load_model(tmp_path).eval()
    assert torch.equal(logits(again, ids), moved)
    assert (again.get_output_embeddings().weight is again.get_input_embeddings().weight) == tied
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert (config["model_type"], config["base"]["model_type"], config["num_local_experts"]) == ("ternary_experts", kind, EXPERTS)
    assert (config["vocab_size"], config["max_position_embeddings"]) == (64, 32), "what a tool looks for is at the top"


def test_a_model_without_that_mlp_is_refused_by_name():
    assert "gpt2" in te.config_problem({"model_type": "gpt2"}) and "already has" in te.config_problem({"model_type": "ternary_experts"})
    assert "biases" in te.config_problem({"model_type": "llama", "mlp_bias": True})
    with pytest.raises(ValueError, match="no linear layer named gate_proj"):
        te.add_experts(tiny("phi3"), experts=EXPERTS)
    with pytest.raises(ValueError, match="has a bias"):
        te.add_experts(tiny(mlp_bias=True), experts=EXPERTS)


# ---------------------------------------------------------- X6: packed, for running


def test_ternary_values_are_packed_two_bits_each_and_come_back_as_they_were():
    weight = torch.randn(7, 9, generator=torch.Generator().manual_seed(6))  # 63 values: not a whole number of bytes
    packed, scale = te.pack_ternary(weight)
    assert packed.dtype == torch.uint8 and packed.numel() == 16
    values = te.unpack_ternary(packed, 63, torch.float32).reshape(7, 9)
    assert set(values.unique().tolist()) == {-1.0, 0.0, 1.0}
    assert torch.allclose(values * scale, matmulfree.quantise_weight(weight), atol=1e-7)


def test_new_routers_start_by_ignoring_what_every_token_shares(ids):
    """X2: left alone, what all tokens share decides the expert, and the spread is luck of the seed."""
    model = te.add_experts(tiny(), experts=EXPERTS, init="copy", seed=1).eval()
    with torch.no_grad():  # a model whose tokens look alike to a router: a large part common to all of them
        model.base.get_input_embeddings().weight += 3.0
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    seen = []
    hooks = [layer.router.register_forward_hook(lambda module, inputs, output, seen=seen: seen.append(inputs[0].detach()))
             for layer in model._routed]  # fmt: skip
    before = model(input_ids=ids, attention_mask=mask).logits
    for hook in hooks:
        hook.remove()
    te.centre_routers(model, [{"input_ids": ids, "attention_mask": mask}])
    assert not model.training
    for layer, read in zip(model._routed, seen):
        shared = read.reshape(-1, read.shape[-1])[mask.reshape(-1).bool()].mean(0)
        assert float((layer.router.weight.detach() @ shared).abs().max()) < 1e-4 * float(shared.norm()), "padding is not counted"
        assert float(layer.router.weight.detach().abs().sum()) > 0
    assert before.shape == model(input_ids=ids, attention_mask=mask).logits.shape
    zero = te.add_experts(tiny(), experts=EXPERTS, init="zero", seed=1).eval()
    same = zero(input_ids=ids).logits
    te.centre_routers(zero, [{"input_ids": ids, "attention_mask": mask}])
    assert torch.equal(zero(input_ids=ids).logits, same), "experts that start at zero still change nothing"


def test_a_packed_layer_rounds_its_input_in_32_bits_whatever_the_model_runs_in():
    """At 16 bits the scale of a small input overflows, and every output would be NaN."""
    torch.manual_seed(7)
    trained = te.TernaryLinear(8, 4)
    layer = te.PackedTernaryLinear(8, 4)
    packed, scale = te.pack_ternary(trained.weight)
    layer.packed.copy_(packed)
    layer.scale.copy_(scale)
    small = torch.randn(3, 8) * 1.0e-4
    assert torch.allclose(layer(small), trained(small), atol=1e-9)
    half = layer.half()(small.half())
    assert half.dtype == torch.float16 and torch.isfinite(half).all()
    assert torch.allclose(half.float(), trained(small), rtol=0.05, atol=1e-6)


def test_a_setting_for_experts_is_never_silently_ignored(world):
    """X4: asked of a model built from a blueprint, which has none."""
    from test_reference_backend import scratch_run

    doc = copy.deepcopy(world.scratch)
    doc["stages"][0]["params"]["trainable"] = "experts"
    assert codes(scratch_run, world, "scratch-experts", doc=doc) == {"unsupported_stage"}


@pytest.mark.parametrize("kind", ["llama", "gemma"])
def test_a_packed_model_computes_what_the_model_did_from_an_eighth_of_the_expert_memory(kind, ids, world, tmp_path):
    model = te.add_experts(tiny(kind), experts=EXPERTS, init="copy", seed=3).eval()
    (tmp_path / "trained").mkdir()
    model.save_pretrained(str(tmp_path / "trained"))
    shutil.copyfile(world.tokenizer_file, tmp_path / "trained" / "tokenizer.json")
    expected = logits(model, ids)

    sizes = te.pack_model(tmp_path / "trained", tmp_path / "packed")
    weights = EXPERTS * 3 * 32 * 64 * 2  # in every layer, each expert's three matrices
    assert sizes["experts_before"] == weights * 4, "full precision, as trained: 32 bits a weight"
    assert sizes["experts_after"] == weights // 4 + EXPERTS * 3 * 2 * 4, "two bits a weight, and a scale a matrix"
    assert sizes["rest_after"] == sizes["rest_before"]
    assert (tmp_path / "packed" / "tokenizer.json").is_file() and not (tmp_path / "packed" / "optimizer.pt").exists()

    packed = te.load_model(tmp_path / "packed").eval()
    held = te.memory(packed)  # what the loaded model holds: the stored weights, and a small table of constants
    assert packed.config.packed and held["experts"] == sizes["experts_after"] and 0 <= held["rest"] - sizes["rest_after"] <= 128
    assert torch.allclose(logits(packed, ids), expected, atol=1e-5)
    assert not any(".mlp.experts." in name for name, _ in packed.named_parameters()), "nothing of an expert is left to train"
    written = packed.base.generate(ids, max_new_tokens=3, do_sample=False)
    assert written.shape == (2, 12) and torch.equal(written[:, :9], ids), "the model inside writes text as any model does"
    assert describe_directory(tmp_path / "packed", "packed").family == "moe"
    with pytest.raises(ValueError, match="already packed"):
        te.pack_model(tmp_path / "packed", tmp_path / "twice")
    with pytest.raises(ValueError, match="one of float32, float16, bfloat16"):
        te.pack_model(tmp_path / "trained", tmp_path / "wrong", precision="int8")


def test_the_rest_of_a_packed_model_can_be_stored_in_half_precision(ids, tmp_path):
    model = te.add_experts(tiny(), experts=EXPERTS, init="copy", seed=3).eval()
    model.save_pretrained(str(tmp_path / "trained"))
    sizes = te.pack_model(tmp_path / "trained", tmp_path / "packed", precision="bfloat16")
    assert sizes["rest_after"] * 2 == sizes["rest_before"]
    packed = te.load_model(tmp_path / "packed").eval()
    assert packed.config.precision == "bfloat16" and next(packed.parameters()).dtype == torch.bfloat16
    assert 0 <= te.memory(packed)["rest"] - sizes["rest_after"] <= 128
    found, expected = logits(packed, ids).float(), logits(model, ids)
    assert (found.argmax(-1) == expected.argmax(-1)).float().mean() > 0.8, "the same model, as nearly as 16 bits allow"


def stored(tmp_path, precision):
    """A dense checkpoint on disk in ``precision``, loaded as a run loads it: released models are stored in 16 bits."""
    from transformers import AutoModelForCausalLM

    tiny().to(precision).save_pretrained(str(tmp_path / "dense"))
    return AutoModelForCausalLM.from_pretrained(str(tmp_path / "dense")).eval()


def test_experts_are_held_in_32_bits_beside_a_model_stored_in_16(ids, tmp_path):
    """What training adds up in an expert's weights is lost in 16 bits; the model's own weights stay as they are."""
    dense = stored(tmp_path, torch.bfloat16)
    assert next(dense.parameters()).dtype == torch.bfloat16
    expected = logits(dense, ids)
    model = te.add_experts(dense, experts=EXPERTS, init="zero", seed=3)
    assert torch.equal(logits(model, ids), expected), "experts that start at zero change nothing"

    def kinds(model):
        return {te.is_added(name): parameter.dtype for name, parameter in model.named_parameters()}

    assert kinds(model) == {True: torch.float32, False: torch.bfloat16}
    te.train_only_experts(model)
    model.train()
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1.0e-5)
    model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss.backward()
    optimizer.step()
    changed = {name for name, parameter in model.named_parameters() if not torch.equal(parameter, before[name])}
    assert changed and all(te.is_added(name) for name in changed)
    assert any(name.endswith("gate_proj.weight") for name in changed), "a step this small is kept: in 16 bits it would be lost"

    model.eval().save_pretrained(str(tmp_path / "trained"))
    again = te.load_model(tmp_path / "trained").eval()
    assert kinds(again) == {True: torch.float32, False: torch.bfloat16}
    for (name, parameter), (_, loaded) in zip(model.named_parameters(), again.named_parameters()):
        assert torch.equal(parameter, loaded), f"{name} is exactly what was saved"
    assert torch.equal(logits(again, ids), logits(model, ids))

    sizes = te.pack_model(tmp_path / "trained", tmp_path / "packed")
    assert sizes["rest_after"] == sizes["rest_before"], "the model's own weights were 16 bits already"
    packed = te.load_model(tmp_path / "packed").eval()
    assert packed.config.precision == "bfloat16"
    assert {parameter.dtype for parameter in packed.parameters()} == {torch.bfloat16}
    assert {buffer.dtype for name, buffer in packed.named_buffers() if name.endswith(".scale")} == {torch.bfloat16}
    found, wanted = logits(packed, ids).float(), logits(model, ids).float()
    assert (found.argmax(-1) == wanted.argmax(-1)).float().mean() > 0.8


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_a_packed_model_is_in_one_precision_whatever_its_checkpoint_said(precision, ids, tmp_path):
    """The model inside names a precision in its configuration (32 bits here); the packed model's is the one asked for."""
    te.add_experts(stored(tmp_path, torch.float32), experts=EXPERTS, seed=3).save_pretrained(str(tmp_path / "trained"))
    te.pack_model(tmp_path / "trained", tmp_path / "packed", precision=precision)
    packed = te.load_model(tmp_path / "packed").eval()
    kinds = {tensor.dtype for tensor in packed.state_dict().values() if tensor.is_floating_point()}
    assert kinds == {getattr(torch, precision)}
    assert torch.isfinite(logits(packed, ids).float()).all()
    assert packed.base.generate(ids, max_new_tokens=2, do_sample=False).shape == (2, 11)


def test_the_pack_command_writes_the_packed_model_and_says_what_it_takes(ids, tmp_path, capsys):
    te.add_experts(tiny(), experts=EXPERTS, seed=3).save_pretrained(str(tmp_path / "trained"))
    assert main(["pack", str(tmp_path / "trained"), "--out", str(tmp_path / "packed")]) == 0
    said = capsys.readouterr().out
    assert "experts:" in said and "(two bits a weight)" in said and "not for more training" in said
    assert main(["pack", str(tmp_path / "trained"), "--out", str(tmp_path / "packed")]) == 2
    assert "already holds something" in capsys.readouterr().err
    tiny().save_pretrained(str(tmp_path / "dense"))
    assert main(["pack", str(tmp_path / "dense"), "--out", str(tmp_path / "other")]) == 2
    assert "nothing in it to pack" in capsys.readouterr().err


# ------------------------------------------------- X2–X5: recipes and the backend


def experts_doc(base, params=None, **transform):
    """The LoRA recipe for the dense checkpoint, turned into: add experts, then train them alone."""
    doc = copy.deepcopy(base.recipe)
    doc["name"] = "tiny-cats-ternary-experts"
    doc["init"]["transforms"] = [{"kind": "ternary_experts", "experts": EXPERTS, "init": "zero", "acknowledge": ACK, **transform}]
    doc["abort"]["min_router_entropy"] = 0.2
    doc["stages"][0].update(method="full", exit_gate=GATE + [{"metric": "router_entropy", "higher_is_better": True, "floor": 0.2}],
                            params={"batch_size": 8, "max_steps": 16, "checkpoint_every": 8, "learning_rate": 1.0e-2,
                                    "trainable": "experts", **(params or {})})  # fmt: skip
    return doc


def experts_run(world, base, out, doc=None, path=None, recipe=False):
    backend = Watching(checkpoints={"local/tiny-cats": path or base.path}, device="cpu")
    options = dict(backend=backend, manifest=world.birds, data_root=world.birds_root, out_dir=world.root / out,
                   eval_manifest=world.birds_eval, eval_root=world.birds_eval_root)  # fmt: skip
    parsed = parse_recipe(doc or experts_doc(base))
    return (run_recipe(parsed, **options) if recipe else run_stage(parsed, "sft", **options)), backend


def in_16_bits(base, folder):
    """The dense checkpoint stored in 16 bits, as released models are, and its revision."""
    from transformers import AutoModelForCausalLM

    shutil.copytree(base.path, folder)
    AutoModelForCausalLM.from_pretrained(str(base.path)).to(torch.bfloat16).save_pretrained(str(folder))
    return describe_directory(folder, "tiny-cats").revision


def precisions(folder):
    model = te.load_model(folder)
    return {te.is_added(name): parameter.dtype for name, parameter in model.named_parameters()}


def test_a_checkpoint_stored_in_16_bits_keeps_its_weights_as_they_are_and_trains_experts_in_32(world, base, tmp_path):
    """X1, X4: only weights that are trained need 32 bits."""
    folder = tmp_path / "tiny-cats-16"
    revision = in_16_bits(base, folder)
    doc = experts_doc(base)
    doc["init"]["revision"] = revision
    result, _ = experts_run(world, base, "ternary-experts-16", doc, path=folder)
    assert result.status == "promoted"
    assert precisions(result.exported) == {True: torch.float32, False: torch.bfloat16}
    from transformers import AutoModelForCausalLM

    dense = AutoModelForCausalLM.from_pretrained(str(folder)).state_dict()
    after = te.load_model(result.exported).state_dict()
    inside = {name: f"base.{name}".replace(".mlp.", ".mlp.shared.") for name in dense}  # a layer's MLP is now beside its experts
    assert all(torch.equal(after[inside[name]], weight) for name, weight in dense.items()), "the model's own weights are untouched"

    everything = experts_doc(base, {"trainable": "all", "learning_rate": 3.0e-3}, init="copy")
    everything["init"]["revision"] = revision
    result, _ = experts_run(world, base, "ternary-experts-16-all", everything, path=folder)
    assert result.status == "promoted"
    assert precisions(result.exported) == {True: torch.float32, False: torch.float32}, "what is trained is trained in 32 bits"


def test_a_step_can_compute_in_16_bits_while_the_weights_stay_in_32(world, base, ids):
    """`autocast: bf16`: less memory for what a step holds; the weights, gradients and optimizer are not touched by it."""
    model = te.add_experts(tiny(), experts=EXPERTS, init="copy", seed=3).train()
    mask = torch.ones_like(ids)
    plain = model(input_ids=ids, attention_mask=mask, labels=ids, output_router_logits=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(input_ids=ids, attention_mask=mask, labels=ids, output_router_logits=True)
    assert output.logits.dtype == torch.bfloat16 and all(found.dtype == torch.float32 for found in output.router_logits)
    assert all(torch.equal(found.argmax(-1), wanted.argmax(-1)) for found, wanted in zip(output.router_logits[:1], plain.router_logits[:1]))
    assert float(output.loss.detach()) == pytest.approx(float(plain.loss.detach()), rel=0.02)
    output.loss.float().backward()
    gradients = {parameter.grad.dtype for name, parameter in model.named_parameters() if te.is_added(name) and parameter.grad is not None}
    assert gradients == {torch.float32}

    result, _ = experts_run(world, base, "ternary-experts-autocast", experts_doc(base, {"autocast": "bf16"}))
    assert result.status == "promoted"

    def rendered(out):
        return json.loads(next((world.root / out / "config").glob("*.json")).read_text(encoding="utf-8"))

    assert rendered("ternary-experts-autocast")["autocast"] == "bf16"
    experts_run(world, base, "ternary-experts-plain", experts_doc(base))
    assert "autocast" not in rendered("ternary-experts-plain"), "a stage without it renders as it always did"
    assert codes(experts_run, world, base, "ternary-experts-autocast-bad", experts_doc(base, {"autocast": "fp8"})) == {"invalid_param"}


def test_a_model_laid_out_as_a_release_is_downloaded_goes_through_every_command(tmp_path, capsys, monkeypatch):
    """What a real checkpoint has and a model made for a test has not: weights in 16 bits, room for more tokens
    than its tokenizer uses, a licence the Hub does not list by name, tied embeddings, and the download tool's own folder."""
    import random

    import tokenizers
    from transformers import Qwen2Config, Qwen2ForCausalLM

    yaml = pytest.importorskip("yaml")
    monkeypatch.chdir(tmp_path)
    rng = random.Random(0)
    animals, verbs = ["cat", "dog", "bird", "fish", "horse", "fox", "owl", "frog"], ["sees", "likes", "follows", "hears", "finds"]

    def line():
        return f"the {rng.choice(animals)} {rng.choice(verbs)} the {rng.choice(animals)} by the river ."

    for name, count in (("raw", 96), ("raw-held-out", 24)):
        (tmp_path / name).mkdir()
        rows = [{"messages": [{"role": "user", "content": line()}, {"role": "assistant", "content": line()}]} for _ in range(count)]
        (tmp_path / name / "chats.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    model = tmp_path / "checkpoints" / "Tiny-Coder"
    model.mkdir(parents=True)
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator([line() for _ in range(300)] + ["user assistant"],
                                  tokenizers.trainers.BpeTrainer(vocab_size=100, special_tokens=["<unk>", "<s>", "</s>"]))  # fmt: skip
    tokenizer.save(str(model / "tokenizer.json"))
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=tokenizer.get_vocab_size() + 37, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64, tie_word_embeddings=True)  # fmt: skip
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(str(model))
    (model / "README.md").write_text("---\nlicense: other\nlicense_name: tiny-research\nlicense_link: LICENSE\n---\n", encoding="utf-8")
    notes = model / ".cache" / "huggingface" / "download"
    notes.mkdir(parents=True)
    (notes / "config.json.metadata").write_text("fetched at 1", encoding="utf-8")

    def run(*arguments):
        return main([str(argument) for argument in arguments])

    assert run("convert", "raw/chats.jsonl", "--license", "CC-BY-4.0", "--out", "data") == 0
    assert run("convert", "raw-held-out/chats.jsonl", "--license", "CC-BY-4.0", "--out", "eval") == 0
    assert run("recipe", "--data", "data", "--eval", "eval", "--checkpoint", "tiny-org/Tiny-Coder=checkpoints/Tiny-Coder",
               "--ternary-experts", 2, "--name", "tiny-coder-experts", "--max-seq-len", 32, "--batch-size", 8) == 0  # fmt: skip
    recipe = yaml.safe_load((tmp_path / "recipe.yaml").read_text(encoding="utf-8"))
    assert recipe["data"]["licenses"] == ["CC-BY-4.0", "LicenseRef-tiny-research"]
    recipe["stages"][0]["params"]["autocast"] = "bf16"
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(recipe), encoding="utf-8")
    (notes / "config.json.metadata").write_text("fetched at 2", encoding="utf-8")  # the tool's notes are not the model
    capsys.readouterr()
    assert run("train", "recipe.yaml", "--data", "data", "--eval", "eval", "--out", "runs/tiny", "--device", "cpu",
               "--checkpoint", "tiny-org/Tiny-Coder=checkpoints/Tiny-Coder") == 0, capsys.readouterr()  # fmt: skip
    assert "promoted" in capsys.readouterr().out
    exported = tmp_path / "runs" / "tiny" / "01-sft" / "export"
    assert precisions(exported) == {True: torch.float32, False: torch.bfloat16}
    assert run("pack", exported, "--out", "packed/tiny") == 0
    packed = te.load_model(tmp_path / "packed" / "tiny").eval()
    assert {tensor.dtype for tensor in packed.state_dict().values() if tensor.is_floating_point()} == {torch.bfloat16}
    assert packed.base.get_input_embeddings().weight is packed.base.get_output_embeddings().weight
    prompt = torch.tensor([tokenizer.encode("the cat sees").ids])
    assert packed.base.generate(prompt, max_new_tokens=4, do_sample=False).shape[1] == prompt.shape[1] + 4


def gate_of(result):
    return next(entry for entry in read_record(result.record) if entry["kind"] == "gate")


@pytest.fixture(scope="module")
def trained(world, base):
    return experts_run(world, base, "ternary-experts")


def test_a_dense_checkpoint_is_given_experts_and_only_they_are_trained(world, base, trained):
    """X2, X4, S6: the run starts as the dense model, and ends with the dense weights untouched."""
    result, backend = trained
    assert result.status == "promoted" and all(len(step["expert_load"]) == EXPERTS for step in backend.reported)
    info = describe_directory(result.exported, "tiny-cats-experts")
    assert info.family == "moe" and info.vocab_size == base.described.vocab_size

    gate = gate_of(result)
    dense = ReferenceBackend(checkpoints={"local/tiny-cats": base.path}, device="cpu")
    plain = parse_recipe(base.recipe)
    before = dense.evaluate(plain, plain.stage("sft"), None, read_records(world.birds_eval, world.birds_eval_root))
    assert gate["baseline"]["eval_loss"] == pytest.approx(before["eval_loss"], abs=1.0e-5), "step 0 is the dense model"
    assert gate["candidate"]["eval_loss"] < gate["baseline"]["eval_loss"] and 0.2 < gate["candidate"]["router_entropy"] <= 1.0

    _, transformers, _ = _libraries()
    weights, old = _load(transformers, result.exported).state_dict(), _load(transformers, base.path).state_dict()
    for name, value in old.items():
        assert torch.equal(weights["base." + name.replace(".mlp.", ".mlp.shared.")], value), f"{name} was frozen"
    assert weights["base.model.layers.0.mlp.experts.0.down_proj.weight"].any(), "the experts were trained"
    assert not torch.equal(weights["base.model.layers.0.mlp.experts.0.down_proj.weight"],
                           weights["base.model.layers.0.mlp.experts.1.down_proj.weight"])  # fmt: skip


def test_the_run_says_what_was_added_and_what_was_trained(world, trained):
    rendered = json.loads(next((world.root / "ternary-experts" / "config").glob("*.json")).read_text(encoding="utf-8"))
    assert rendered["model"]["ternary_experts"] == {"experts": EXPERTS, "top_k": 1, "init": "zero", "router_aux_loss_coef": 0.01,
                                                    "router_start_batches": te.ROUTER_START_BATCHES,
                                                    "tolerance": reference.UPCYCLE_TOLERANCE}  # fmt: skip
    assert rendered["model"]["trainable"] == "experts" and "trainable" not in rendered


def test_started_as_copies_and_trained_whole_the_models_own_weights_move_too(world, base):
    """X2, X4: the paper's start, and ``trainable: all``."""
    result, _ = experts_run(world, base, "ternary-experts-all", experts_doc(base, {"trainable": "all", "learning_rate": 3.0e-3}, init="copy"))
    assert result.status == "promoted"
    rendered = json.loads(next((world.root / "ternary-experts-all" / "config").glob("*.json")).read_text(encoding="utf-8"))
    assert "tolerance" not in rendered["model"]["ternary_experts"], "experts that start as copies change the model: nothing to check"
    _, transformers, _ = _libraries()
    weights, old = _load(transformers, result.exported).state_dict(), _load(transformers, base.path).state_dict()
    assert not torch.equal(weights["base.model.layers.0.self_attn.q_proj.weight"], old["model.layers.0.self_attn.q_proj.weight"])


def test_a_later_stage_trains_the_experts_on_without_adding_more(world, base):
    """B9: the transform is applied to the recipe's checkpoint, once."""
    doc = experts_doc(base)
    doc["stages"].append({**copy.deepcopy(doc["stages"][0]), "name": "tune",
                          "exit_gate": [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.05}]})  # fmt: skip
    doc["stages"][1]["params"].update(max_steps=6, checkpoint_every=6, learning_rate=1.0e-3)
    result, _ = experts_run(world, base, "ternary-experts-then-tuned", doc, recipe=True)
    assert result.complete and [stage.status for stage in result.stages] == ["promoted", "promoted"]
    config = json.loads((result.checkpoint / "config.json").read_text(encoding="utf-8"))
    assert (config["model_type"], config["num_local_experts"], config["base"]["model_type"]) == ("ternary_experts", EXPERTS, "llama")


def test_a_model_with_experts_is_a_checkpoint_like_any_other_and_a_packed_one_is_not_trained(world, base, trained, tmp_path):
    released = tmp_path / "tiny-experts"
    info = ReferenceBackend(device="cpu").export(trained[0].checkpoint, released, license="apache-2.0")
    doc = copy.deepcopy(base.recipe)
    doc["init"].update(checkpoint="local/tiny-experts", revision=info.revision)
    doc["abort"]["min_router_entropy"] = 0.2
    doc["stages"][0].update(method="full", params={"batch_size": 8, "max_steps": 4, "checkpoint_every": 4, "learning_rate": 1.0e-3,
                                                   "trainable": "experts"})  # fmt: skip

    def run(out, doc, path=released):
        backend = ReferenceBackend(checkpoints={"local/tiny-experts": path}, device="cpu")
        return run_stage(parse_recipe(doc), "sft", backend=backend, manifest=world.birds, data_root=world.birds_root,
                         out_dir=tmp_path / out, eval_manifest=world.birds_eval, eval_root=world.birds_eval_root)  # fmt: skip

    assert run("again", doc).steps == 4
    with_adapter = copy.deepcopy(doc)
    with_adapter["stages"][0].update(method="lora", params={"batch_size": 8, "max_steps": 4})
    assert codes(run, "lora", with_adapter) == {"unsupported_stage"}
    more = copy.deepcopy(doc)
    more["init"]["transforms"] = [{"kind": "ternary_experts", "experts": 2, "acknowledge": ACK}]
    assert codes(run, "more", more) == {"architecture_mismatch"}, "P9: experts are added to a dense model"

    packed = tmp_path / "packed"
    te.pack_model(released, packed)
    shutil.copyfile(released / "README.md", packed / "README.md")
    for_packed = copy.deepcopy(doc)
    for_packed["init"]["revision"] = describe_directory(packed, "local/tiny-experts").revision
    assert codes(run, "packed-run", for_packed, packed) == {"unsupported_stage"}


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda doc: doc["stages"][0].update(method="lora"), {"unsupported_stage"}),
        (lambda doc: doc["abort"].pop("min_router_entropy"), {"missing_router_guardrail"}),
        (lambda doc: doc["init"]["transforms"][0].update(top_k=5), {"invalid_param"}),
        (lambda doc: doc["init"]["transforms"][0].update(experts=1), {"invalid_param"}),
        (lambda doc: doc["init"]["transforms"][0].update(init="random"), {"invalid_param"}),
        (lambda doc: doc["init"]["transforms"][0].update(router_aux_loss_coef="high"), {"invalid_param"}),
        (lambda doc: doc["init"]["transforms"][0].update(expert_size=128), {"unknown_param"}),
        (lambda doc: doc["stages"][0]["params"].update(trainable="some"), {"invalid_param"}),
    ],
)
def test_experts_that_cannot_be_added_as_written_are_refused_before_any_compute(world, base, change, expected):
    doc = experts_doc(base)
    change(doc)
    assert codes(experts_run, world, base, "experts-refused", doc) == expected


def test_what_the_setting_and_the_transform_are_for(world, base):
    plain = copy.deepcopy(base.recipe)
    plain["stages"][0].update(method="full", params={"batch_size": 8, "max_steps": 4, "trainable": "experts"})
    assert codes(experts_run, world, base, "no-experts", plain) == {"unsupported_stage"}, "a model with none to train"

    both = experts_doc(base)
    both["init"]["transforms"].append({"kind": "moe_upcycle", "experts": 4, "top_k": 2, "acknowledge": ACK})
    with pytest.raises(RecipeError) as refused:
        parse_recipe(both)
    assert "conflicting_transforms" in refused.value.codes

    other = world.root / "experts-not-llama"
    shutil.copytree(base.path, other)
    config = json.loads((other / "config.json").read_text(encoding="utf-8"))
    (other / "config.json").write_text(json.dumps({**config, "model_type": "gpt_neox"}), encoding="utf-8")
    doc = experts_doc(base)
    doc["init"]["revision"] = describe_directory(other, "local/tiny-cats").revision
    assert codes(experts_run, world, base, "experts-neox", doc, other) == {"unsupported_transform"}


def test_experts_meant_to_change_nothing_that_do_are_not_trained(world, base, monkeypatch):
    """X2: the check is made on the model about to be trained, every time one is built."""
    real = te.add_experts

    def damaged(*args, **options):
        model = real(*args, **options)
        with torch.no_grad():
            model.base.model.layers[0].mlp.experts[0].down_proj.weight.fill_(0.05)
        return model

    monkeypatch.setattr(te, "add_experts", damaged)
    with pytest.raises(BackendError, match="still differ") as caught:
        experts_run(world, base, "experts-damaged")
    assert caught.value.codes == ("upcycle_mismatch",)
    assert not list((world.root / "experts-damaged").glob("checkpoints/*"))


def test_the_reference_backend_is_chosen_for_it_even_with_a_gpu(base):
    capabilities = {"reference": ReferenceBackend(device="cpu").capabilities(), "llamafactory": LlamaFactoryBackend.capabilities(None)}
    assert "ternary_experts" in capabilities["reference"] and "ternary_experts" not in capabilities["llamafactory"]
    assert choose_backend(parse_recipe(experts_doc(base)), "sft", "dense", capabilities, gpu=True) == "reference"


# -------------------------------------------------------------- X5: the recipe command


def folder(kind, name="data", records=4000):
    return template.DataFolder(__import__("pathlib").Path(name), str(len(name)) * 64, kind, records, ("MIT",))


CHECKPOINT = CheckpointInfo("my-org/base-model", "1" * 40, "2" * 64, 32000, "dense", "3" * 64, "apache-2.0", 4096)


def test_the_recipe_command_adds_experts_and_trains_them_alone():
    recipe = template.build([folder("conversation", "chats"), folder("text", "docs")], checkpoint=CHECKPOINT, ternary_experts=4, method="lora")
    assert recipe["init"]["transforms"] == [{"kind": "ternary_experts", "experts": 4, "top_k": 1, "init": "copy", "acknowledge": ACK}]
    assert recipe["init"]["seed"] == 1 and recipe["abort"]["min_router_entropy"] == 0.5
    assert [(stage["kind"], stage["method"], stage["params"]["trainable"]) for stage in recipe["stages"]] == [
        ("pretrain", "full", "experts"), ("sft", "full", "experts")]  # fmt: skip
    assert all(stage["params"]["learning_rate"] == template.TERNARY_EXPERTS_LR == 1.0e-4 for stage in recipe["stages"])
    gates = [[gate["metric"] for gate in stage["exit_gate"]] for stage in recipe["stages"]]
    assert gates == [["eval_loss", "router_entropy"], ["eval_loss"]]


def test_what_cannot_go_with_added_experts_is_refused():
    for options, said in (
        ({"tokenizer": TokenizerInfo("4" * 64, 32000)}, "give --checkpoint, not --tokenizer"),
        ({"checkpoint": CHECKPOINT, "moe": 4}, "give one"),
        ({"checkpoint": CheckpointInfo("a/moe", "1" * 40, "2" * 64, 32000, "moe", "3" * 64, "mit", 4096)}, "a/moe is moe"),
    ):
        with pytest.raises(ValueError, match=said):
            template.build([folder("text")], ternary_experts=4, **options)
    with pytest.raises(ValueError, match="2 ternary experts or more"):
        template.build([folder("text")], checkpoint=CHECKPOINT, ternary_experts=1)
    with pytest.raises(ValueError, match="a dpo stage runs on LLaMA-Factory"):
        template.build([folder("text"), folder("preference", "pairs")], checkpoint=CHECKPOINT, ternary_experts=4)


def test_the_command_takes_the_option_and_says_what_it_wrote(world, base, tmp_path, capsys):
    out = tmp_path / "recipe.yaml"
    assert main(["recipe", "--data", str(world.birds_root), "--eval", str(world.birds_eval_root), "--checkpoint",
                 f"local/tiny-cats={base.path}", "--ternary-experts", "4", "--max-seq-len", "32", "--out", str(out)]) == 0  # fmt: skip
    assert "with 4 ternary experts added to every layer (only they are trained)" in capsys.readouterr().out
    written = out.read_text(encoding="utf-8")
    assert "kind: ternary_experts" in written and "trainable: experts" in written and "min_router_entropy: 0.5" in written


# ------------------------------------------------------------------- experts beside some layers only


def test_the_layers_a_command_names_are_read_as_written():
    assert te.layer_choice("all", 8) is None
    assert te.layer_choice("last:3", 8) == [5, 6, 7] and te.layer_choice("first:2", 8) == [0, 1]
    assert te.layer_choice("0,4,6-7", 8) == [0, 4, 6, 7] and te.layer_choice("2-4", 8) == [2, 3, 4]
    for wrong in ("last:9", "last:0", "8", "3-9", "1,1", "some", "", "4-2", "-1"):
        with pytest.raises(ValueError, match="layers"):
            te.layer_choice(wrong, 8)
    assert te.layers_problem([1, 3]) is None and te.layers_problem([1, 3], 4) is None
    assert "numbered 0 to 3" in te.layers_problem([1, 4], 4)
    for wrong in ([], [1, 1], [-1], [1.5], "1", [True]):
        assert "layers is a list" in te.layers_problem(wrong)


def test_experts_can_be_given_to_some_layers_and_the_others_stay_as_they_were(ids, tmp_path):
    dense = tiny(num_hidden_layers=4)
    before = logits(dense, ids)
    everywhere = te.memory(te.add_experts(tiny(num_hidden_layers=4), experts=EXPERTS))["experts"]
    model = te.add_experts(dense, experts=EXPERTS, init="zero", seed=3, layers=[3, 1]).eval()
    assert [isinstance(layer.mlp, te.RoutedMLP) for layer in model.base.model.layers] == [False, True, False, True]
    assert model.config.expert_layers == [1, 3] and te.memory(model)["experts"] == everywhere // 2
    assert torch.equal(logits(model, ids), before)
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids, output_router_logits=True)
    assert len(output.router_logits) == 2 and torch.isfinite(output.loss)
    assert te.train_only_experts(model) == sum(p.numel() for name, p in model.named_parameters() if ".layers.1.mlp." in name
                                               and te.is_added(name)) * 2  # fmt: skip

    with torch.no_grad():
        model.base.model.layers[3].mlp.experts[0].down_proj.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(5))
    moved = logits(model, ids)
    model.save_pretrained(str(tmp_path / "saved"))
    assert json.loads((tmp_path / "saved" / "config.json").read_text(encoding="utf-8"))["expert_layers"] == [1, 3]
    assert torch.equal(logits(te.load_model(tmp_path / "saved").eval(), ids), moved)
    te.pack_model(tmp_path / "saved", tmp_path / "packed")
    assert torch.allclose(logits(te.load_model(tmp_path / "packed").eval(), ids), moved, atol=1.0e-5)

    with pytest.raises(ValueError, match="numbered 0 to 3"):
        te.add_experts(tiny(num_hidden_layers=4), experts=EXPERTS, layers=[4])
    assert ("invalid_param", "ternary_experts." + te.layers_problem([])) in te.transform_problems({"experts": 4, "layers": []})


def test_a_recipe_gives_experts_to_the_layers_it_names_and_says_so_only_then(world, base):
    result, backend = experts_run(world, base, "ternary-experts-one-layer", experts_doc(base, layers=[1]))
    assert result.status == "promoted" and all(len(step["expert_load"]) == EXPERTS for step in backend.reported)
    _, transformers, _ = _libraries()
    weights = _load(transformers, result.exported).state_dict()
    assert "base.model.layers.1.mlp.experts.0.down_proj.weight" in weights and "base.model.layers.1.mlp.shared.up_proj.weight" in weights
    assert "base.model.layers.0.mlp.up_proj.weight" in weights and not any(".layers.0.mlp.experts." in name for name in weights)

    def rendered(out):
        return json.loads(next((world.root / out / "config").glob("*.json")).read_text(encoding="utf-8"))

    assert rendered("ternary-experts-one-layer")["model"]["ternary_experts"]["layers"] == [1]
    experts_run(world, base, "ternary-experts-every-layer", experts_doc(base))
    assert "layers" not in rendered("ternary-experts-every-layer")["model"]["ternary_experts"], "a recipe without it renders as it did"
    for wrong in ([7], [], "last"):
        assert codes(experts_run, world, base, "ternary-experts-wrong-layers", experts_doc(base, layers=wrong)) == {"invalid_param"}

    assert template.build([folder("conversation")], checkpoint=CHECKPOINT, ternary_experts=4, expert_layers=[5, 4], validate=False)[
        "init"]["transforms"][0]["layers"] == [4, 5]  # fmt: skip
    assert "layers" not in template.build([folder("conversation")], checkpoint=CHECKPOINT, ternary_experts=4, validate=False)[
        "init"]["transforms"][0]  # fmt: skip


def test_the_recipe_command_takes_the_layers(world, base, tmp_path, capsys):
    out = tmp_path / "recipe.yaml"
    arguments = ["recipe", "--data", str(world.birds_root), "--eval", str(world.birds_eval_root), "--checkpoint",
                 f"local/tiny-cats={base.path}", "--max-seq-len", "32", "--out", str(out)]  # fmt: skip
    assert main(arguments + ["--ternary-experts", "2", "--expert-layers", "last:1"]) == 0
    count = json.loads((base.path / "config.json").read_text(encoding="utf-8"))["num_hidden_layers"]
    assert f"with 2 ternary experts added to 1 layers ({count - 1}) (only they are trained)" in capsys.readouterr().out
    assert f"layers: [{count - 1}]" in out.read_text(encoding="utf-8")
    assert main(arguments + ["--out", str(tmp_path / "other.yaml"), "--expert-layers", "last:1"]) == 2
    assert "give both" in capsys.readouterr().err
    assert main(arguments + ["--out", str(tmp_path / "other.yaml"), "--ternary-experts", "2", "--expert-layers", "last:99"]) == 2
    assert "layers" in capsys.readouterr().err


# ------------------------------------------------------------------- X7: upcycling without training


def saved_dense(folder, kind="llama", precision=None, **changes):
    """A dense model as a checkpoint folder, and the model itself."""
    dense = tiny(kind, **changes)
    if precision is not None:
        dense = dense.to(precision)
    dense.save_pretrained(str(folder))
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    return dense


def same_weights(one, other):
    one, other = one.state_dict(), other.state_dict()
    assert one.keys() == other.keys()
    for name, value in one.items():
        assert value.dtype == other[name].dtype and torch.equal(value, other[name]), name


@pytest.mark.parametrize("init", te.INITS)
@pytest.mark.parametrize("layers", [None, [0, 2]])
def test_upcycling_writes_what_adding_experts_in_memory_makes_a_weight_at_a_time(init, layers, ids, tmp_path):
    dense = saved_dense(tmp_path / "dense", num_hidden_layers=3)
    before = logits(dense, ids)
    sizes = te.upcycle_checkpoint(tmp_path / "dense", tmp_path / "out", experts=EXPERTS, init=init, seed=7, layers=layers,
                                  shard_bytes=40_000)  # fmt: skip
    assert sizes["files"] > 1 and sizes["layers"] == (layers or [0, 1, 2]), "written in several files, none held whole"
    assert (tmp_path / "out" / "model.safetensors.index.json").is_file() and (tmp_path / "out" / "tokenizer.json").is_file()
    assert not list((tmp_path / "out").glob("part-*"))
    written = te.load_model(tmp_path / "out").eval()
    wanted = te.add_experts(dense, experts=EXPERTS, init=init, seed=7, layers=layers).eval()
    same_weights(written, wanted)
    assert torch.equal(logits(written, ids), logits(wanted, ids))
    assert torch.equal(logits(written, ids), before) == (init == "zero"), "zero changes nothing; copy does"
    stored = te.memory(written)
    assert sizes["experts"] == stored["experts"] and 0 <= stored["rest"] - sizes["rest"] <= 128, "but for buffers that are not stored"
    config = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert config["routers_started"] is False and config.get("expert_layers") == layers and config["model_type"] == "ternary_experts"


@pytest.mark.parametrize("precision", [None, "float16"])
def test_upcycling_straight_to_a_packed_model_is_packing_the_model_with_experts(precision, ids, tmp_path):
    dense = saved_dense(tmp_path / "dense", "qwen2", torch.bfloat16, tie_word_embeddings=True)
    sizes = te.upcycle_checkpoint(tmp_path / "dense", tmp_path / "packed", experts=EXPERTS, init="copy", seed=7, packed=True,
                                  precision=precision, shard_bytes=40_000)  # fmt: skip
    te.add_experts(dense, experts=EXPERTS, init="copy", seed=7).save_pretrained(str(tmp_path / "trainable"))
    te.pack_model(tmp_path / "trainable", tmp_path / "wanted", precision)
    written, wanted = te.load_model(tmp_path / "packed").eval(), te.load_model(tmp_path / "wanted").eval()
    same_weights(written, wanted)
    assert torch.equal(logits(written, ids), logits(wanted, ids))
    assert {value.dtype for value in written.state_dict().values() if value.is_floating_point()} == {
        getattr(torch, precision or "bfloat16")}  # fmt: skip
    assert written.get_output_embeddings().weight is written.get_input_embeddings().weight, "tied as the model's were"
    assert sizes["experts"] == te.memory(written)["experts"] and written.config.packed
    whole = te.upcycle_checkpoint(tmp_path / "dense", tmp_path / "whole", experts=EXPERTS, init="copy", seed=7)
    assert sizes["experts"] * 16 == pytest.approx(whole["experts"], rel=0.01), "two bits a weight against 32"
    same_weights(te.load_model(tmp_path / "whole"), te.load_model(tmp_path / "trainable"))


def test_a_model_that_cannot_be_upcycled_is_refused_before_anything_is_written(tmp_path):
    saved_dense(tmp_path / "dense")
    te.upcycle_checkpoint(tmp_path / "dense", tmp_path / "experts", experts=2)
    for arguments, said in (
        (dict(source="experts", experts=2), "already has ternary experts"),
        (dict(source="dense", experts=1), "experts \\(2 or more\\)"),
        (dict(source="dense", experts=2, layers=[5]), "numbered 0 to 1"),
        (dict(source="dense", experts=2, precision="float16"), "a precision is for a packed model"),
        (dict(source="dense", experts=2, init="half"), "init must be one of"),
        (dict(source="nothing", experts=2), "no model in"),
    ):
        source = tmp_path / arguments.pop("source")
        with pytest.raises(ValueError, match=said):
            te.upcycle_checkpoint(source, tmp_path / "refused", **arguments)
        assert not (tmp_path / "refused").exists()
    config = json.loads((tmp_path / "dense" / "config.json").read_text(encoding="utf-8"))
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "config.json").write_text(json.dumps({**config, "model_type": "gpt2"}), encoding="utf-8")
    with pytest.raises(ValueError, match="a gpt2 model has not been tried"):
        te.upcycle_checkpoint(tmp_path / "other", tmp_path / "refused", experts=2)


def test_the_upcycle_command_writes_the_model_and_a_run_then_trains_its_experts(world, base, tmp_path, capsys):
    upcycled, packed = tmp_path / "tiny-experts", tmp_path / "tiny-packed"
    count = json.loads((base.path / "config.json").read_text(encoding="utf-8"))["num_hidden_layers"]
    assert main(["upcycle", str(base.path), "--experts", "4", "--layers", "last:1", "--out", str(upcycled)]) == 0
    said = capsys.readouterr().out
    assert f"with 4 ternary experts beside the MLP of 1 layers ({count - 1})" in said and "32 bits a weight, for training" in said
    assert "start at zero: the model computes what the one it was made from computes" in said and "--checkpoint NAME=" in said
    assert main(["upcycle", str(base.path), "--experts", "4", "--out", str(upcycled)]) == 2
    assert "already holds something" in capsys.readouterr().err
    assert main(["upcycle", str(base.path), "--experts", "4", "--init", "copy", "--pack", "--out", str(packed)]) == 0
    said = capsys.readouterr().out
    assert "every layer" in said and "two bits a weight, for running" in said and "its answers are worse" in said
    assert "It is packed" in said and te.load_model(packed).config.packed
    assert main(["upcycle", str(upcycled), "--experts", "4", "--out", str(tmp_path / "twice")]) == 2
    assert "already has ternary experts" in capsys.readouterr().err

    info = describe_directory(upcycled, "local/tiny-experts")
    assert info.family == "moe" and info.license == base.described.license, "the tokenizer and the model card came with it"
    doc = copy.deepcopy(base.recipe)
    doc["init"].update(checkpoint="local/tiny-experts", revision=info.revision)
    doc["abort"]["min_router_entropy"] = 0.5
    doc["stages"][0].update(method="full", params={"batch_size": 8, "max_steps": 8, "checkpoint_every": 8, "learning_rate": 1.0e-3,
                                                   "trainable": "experts"})  # fmt: skip
    backend = ReferenceBackend(checkpoints={"local/tiny-experts": upcycled}, device="cpu")
    result = run_stage(parse_recipe(doc), "sft", backend=backend, manifest=world.birds, data_root=world.birds_root,
                       out_dir=tmp_path / "run", eval_manifest=world.birds_eval, eval_root=world.birds_eval_root)  # fmt: skip
    assert result.steps == 8, "its routers were started on the data before the first step, so the run is not stopped at step 0"
    rendered = json.loads(next((tmp_path / "run" / "config").glob("*.json")).read_text(encoding="utf-8"))
    assert rendered["model"]["router_start_batches"] == te.ROUTER_START_BATCHES
    trained = te.load_model(result.checkpoint if (result.checkpoint / "config.json").is_file() else result.exported)
    assert trained.config.routers_started is True and trained.config.expert_layers == [count - 1]


# ------------------------------------------------------------------- writing text in the terminal


def test_the_generate_command_loads_a_model_and_writes_text_with_it(world, base, tmp_path, capsys, monkeypatch):
    packed = tmp_path / "packed"
    te.upcycle_checkpoint(base.path, packed, experts=EXPERTS, packed=True)
    arguments = ["--prompt", "the cat", "--max-new-tokens", "6", "--device", "cpu"]
    assert main(["generate", str(base.path), *arguments]) == 0
    dense = capsys.readouterr().out
    assert "on the CPU in float32" in dense and "\nthe cat" in dense
    assert main(["generate", str(packed), *arguments]) == 0
    upcycled = capsys.readouterr().out
    assert upcycled.split("\n", 1)[1] == dense.split("\n", 1)[1], "experts that start at zero: the same text as the model it was made from"
    assert len(dense.split("\n", 1)[1].strip()) > len("the cat"), "something was written"

    typed = iter(["the cat", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(typed))
    assert main(["generate", str(packed), "--max-new-tokens", "4", "--device", "cpu"]) == 0
    said = capsys.readouterr().out
    assert "Type a prompt" in said and said.count("the cat") == 1
    assert main(["generate", str(tmp_path / "nothing")]) == 2 and "no model in" in capsys.readouterr().err
    assert main(["generate", str(packed), "--prompt", "x", "--max-new-tokens", "0"]) == 2
