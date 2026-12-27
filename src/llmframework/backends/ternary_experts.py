"""Ternary routed experts beside a model's own MLP (``docs/SPEC.md`` §3.5, X1–X5).

A mixture-of-experts model made from a dense one, in which the experts cost a tenth of
what full-precision ones would. Everything the dense model has stays as it is, in full
precision: its attention, its norms, and each layer's MLP, which every token still goes
through (the *shared* expert). Beside that MLP each layer gets a router and a set of
experts of the MLP's own shape whose weights are ternary (-1, 0 or 1 times one scale
per matrix) and whose inputs are rounded to 8 bits. A token is sent to the ``top_k``
experts its router scores highest, and what they compute, times the router's weight for
them, is added to the MLP's output:

    out = mlp(x) + sum over the chosen experts of p[i] * expert[i](x)

This is the layer of Wang et al., "MoTE: Mixture of Ternary Experts for Memory-efficient
Large Multimodal Models" (2025): this module follows the paper's equations and is not
its authors' code. The ternary layers are the ones the MatMul-free model uses
(``matmulfree.quantise_weight`` and ``quantise_input``), without that model's extra
input normalisation, which the paper's equations do not have.

The experts start in one of two ways. ``copy`` is the paper's: each is a ternary copy
of the layer's MLP, so the converted model is not the dense model any more and training
has to settle it. ``zero`` copies the MLP too but zeroes each expert's output matrix,
so the converted model computes exactly what the dense one did until training moves it.

A trained model keeps every expert weight in full precision, because that is what
training changes. ``pack_model`` writes the finished model for running instead: each
expert weight is stored as the two bits that say -1, 0 or 1, with one scale a matrix,
and a packed model computes from those bits, so an expert takes an eighth of the memory
it would at 16 bits. A packed model cannot be trained further.

This module imports PyTorch: import it only where a model is needed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from llmframework.backends.matmulfree import next_token_loss, quantise_input, quantise_weight

MODEL_TYPE = "ternary_experts"
KIND = "ternary_experts"  # the transform's name in a recipe
INITS = ("copy", "zero")
# What a ``ternary_experts`` transform may say besides its kind and acknowledgement, with defaults.
# One expert a token and a balance weight of 0.01 are the paper's.
DEFAULTS: Mapping[str, Any] = {"top_k": 1, "init": "copy", "router_aux_loss_coef": 0.01}
# ``layers`` is which layers get experts (numbered from 0): absent, every layer.
FIELDS = frozenset({"kind", "acknowledge", "experts", "layers", *DEFAULTS})
# The three matrices of the gated MLP the experts are shaped after.
PARTS = ("gate_proj", "up_proj", "down_proj")
# Architectures whose layers are known to have that MLP: for each, a small model has been
# given experts, checked against the dense one, saved and loaded (``test_ternary_experts``).
SUPPORTED = ("llama", "mistral", "ministral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text", "olmo", "olmo2", "olmo3",
             "smollm3", "granite", "helium", "stablelm", "cohere", "cohere2", "exaone4", "doge", "hunyuan_v1_dense")  # fmt: skip
INITIALIZER_RANGE = 0.02
PRECISIONS = ("float32", "float16", "bfloat16")  # what the full-precision parts of a packed model may be stored in
WEIGHT_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
SHARD_BYTES = 2 << 30  # the most one weight file of a model written by ``upcycle_checkpoint`` holds
_MLP_WEIGHT = re.compile(r"^(?P<stem>.+\.layers\.(?P<layer>\d+)\.mlp)\.(?P<part>gate_proj|up_proj|down_proj)\.(?P<what>weight|bias)$")


def is_ternary_experts(directory: str | Path) -> bool:
    """Whether the checkpoint in ``directory`` is a model with ternary experts, by its config."""
    try:
        return json.loads((Path(directory) / "config.json").read_text(encoding="utf-8")).get("model_type") == MODEL_TYPE
    except (OSError, ValueError, AttributeError):
        return False


def config_problem(config: Mapping[str, Any]) -> str | None:
    """Why a checkpoint with this ``config.json`` cannot be given ternary experts, or None if it can."""
    kind = config.get("model_type")
    if kind == MODEL_TYPE:
        return "the checkpoint already has ternary experts"
    if kind not in SUPPORTED:
        return (f"ternary_experts adds experts beside a gated MLP (gate_proj, up_proj, down_proj), which "
                f"{', '.join(SUPPORTED)} models have; a {kind} model has not been tried")  # fmt: skip
    if config.get("mlp_bias"):
        return "the checkpoint's MLP has biases, which a ternary expert has no place for"
    return None


def layers_problem(layers: Any, count: int | None = None) -> str | None:
    """Why ``layers`` cannot say which of a model's ``count`` layers get experts, or None if it can."""
    whole = isinstance(layers, (list, tuple)) and all(isinstance(index, int) and not isinstance(index, bool) for index in layers)
    if not whole or not layers or len(set(layers)) != len(layers) or min(layers) < 0:
        return "layers is a list of the layers to give experts, numbered from 0, each named once: such as [20, 21, 22, 23]"
    if count is not None and max(layers) >= count:
        return f"layers names layer {max(layers)}, and the model's layers are numbered 0 to {count - 1}"
    return None


def layer_choice(text: str, count: int) -> list[int] | None:
    """The layers a command line names, of a model with ``count``: ``all`` (None),
    ``last:N``, ``first:N``, or numbers and ranges such as ``0,4,8`` or ``20-27``."""
    text = text.strip().lower()
    if text == "all":
        return None
    try:
        if text.startswith(("last:", "first:")):
            end, amount = text.split(":", 1)
            if not 1 <= int(amount) <= count:
                raise ValueError
            chosen = list(range(count - int(amount), count)) if end == "last" else list(range(int(amount)))
        else:
            chosen = []
            for piece in text.split(","):
                first, _, last = piece.partition("-")
                chosen += list(range(int(first), int(last or first) + 1))
            if not chosen:
                raise ValueError
    except ValueError:
        raise ValueError(f"layers: {text!r} is not all, last:N, first:N, or numbers and ranges such as 0,4,8 or 20-27 "
                         f"(the model has {count} layers, numbered from 0)") from None  # fmt: skip
    trouble = layers_problem(chosen, count)
    if trouble:
        raise ValueError(trouble)
    return chosen


def transform_problems(transform: Mapping[str, Any]) -> list[tuple[str, str]]:
    """What is wrong with a ``ternary_experts`` transform, as (code, message) pairs."""
    problems = [("unknown_param", f"ternary_experts.{key} is not a setting of the reference backend")
                for key in sorted(transform.keys() - FIELDS)]  # fmt: skip
    amount, top_k = transform.get("experts"), transform.get("top_k", DEFAULTS["top_k"])
    whole = all(isinstance(value, int) and not isinstance(value, bool) for value in (amount, top_k))
    if not whole or amount < 2 or not 1 <= top_k <= amount:
        problems.append(("invalid_param", "ternary_experts needs experts (2 or more) and a top_k from 1 to experts"))
    if transform.get("init", DEFAULTS["init"]) not in INITS:
        problems.append(("invalid_param", f"ternary_experts.init must be one of {', '.join(INITS)}"))
    coef = transform.get("router_aux_loss_coef", DEFAULTS["router_aux_loss_coef"])
    if isinstance(coef, bool) or not isinstance(coef, (int, float)) or not coef >= 0 or coef == float("inf"):
        problems.append(("invalid_param", f"ternary_experts.router_aux_loss_coef: {coef!r} is not usable"))
    if "layers" in transform and layers_problem(transform["layers"]):
        problems.append(("invalid_param", "ternary_experts." + layers_problem(transform["layers"])))
    return problems


class TernaryLinear(nn.Linear):
    """A linear layer with ternary weights and 8-bit inputs, and no bias. The weights it
    stores and trains are full precision; what it computes with is their rounded form,
    and gradients pass as if nothing was rounded (the straight-through estimator)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x):
        x = x.to(self.weight.dtype)  # rounded in the layer's own 32 bits, whatever the step computes in
        x = x + (quantise_input(x) - x).detach()
        weight = self.weight + (quantise_weight(self.weight) - self.weight).detach()
        return F.linear(x, weight)


def pack_ternary(weight):
    """A weight matrix as its ternary values, two bits each and four to a byte, and the
    scale they are multiplied by: exactly what ``quantise_weight`` computes with."""
    weight = weight.detach().float()
    inverse = 1.0 / weight.abs().mean().clamp(min=1.0e-5)
    values = (weight * inverse).round().clamp(-1, 1).to(torch.int8).reshape(-1)
    codes = torch.where(values < 0, torch.full_like(values, 2), values).to(torch.uint8)  # 0, +1 -> 1, -1 -> 2
    codes = torch.cat([codes, codes.new_zeros((-codes.numel()) % 4)]).reshape(-1, 4)
    return codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6), 1.0 / inverse


def unpack_ternary(packed, count: int, dtype):
    """The first ``count`` ternary values of ``packed``, as -1, 0 and 1 in ``dtype``."""
    codes = torch.stack([(packed >> shift) & 3 for shift in (0, 2, 4, 6)], dim=-1).reshape(-1)[:count]
    return ((codes & 1).to(torch.int8) - (codes >> 1).to(torch.int8)).to(dtype)


class PackedTernaryLinear(nn.Module):
    """A ternary layer of a finished model. What it holds is two bits a weight; the matrix
    it multiplies by is rebuilt from them each time it is used and then let go, so it
    never stays in memory. It computes what the ``TernaryLinear`` it was packed from
    computed, and it cannot be trained."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("packed", torch.zeros((in_features * out_features + 3) // 4, dtype=torch.uint8))
        self.register_buffer("scale", torch.ones(()))

    def forward(self, x):
        # The input is rounded in 32 bits whatever the model runs in: at 16 bits the scale
        # of a small input overflows, and the rounding itself is coarser than the 8 bits kept.
        rounded = quantise_input(x.float()).to(x.dtype)
        weight = unpack_ternary(self.packed, self.in_features * self.out_features, x.dtype)
        return F.linear(rounded, weight.reshape(self.out_features, self.in_features) * self.scale.to(x.dtype))


class TernaryExpert(nn.Module):
    """A gated MLP of ternary layers: ``down(act(gate(x)) * up(x))``."""

    def __init__(self, hidden: int, size: int, act: nn.Module, packed: bool = False):
        super().__init__()
        layer = PackedTernaryLinear if packed else TernaryLinear
        self.gate_proj = layer(hidden, size)
        self.up_proj = layer(hidden, size)
        self.down_proj = layer(size, hidden)
        self.act_fn = act

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def mlp_problem(mlp: nn.Module, compute: bool = True) -> str | None:
    """Why experts cannot be shaped after ``mlp``, or None if they can. Checked on the
    module itself, so a layout that a version of ``transformers`` changed is noticed.
    ``compute=False`` looks at its layers only: a model being loaded has no weights yet."""
    for name in PARTS:
        part = getattr(mlp, name, None)
        if not isinstance(part, nn.Linear):
            return f"its MLP has no linear layer named {name}"
        if part.bias is not None:
            return f"its MLP's {name} has a bias, which a ternary expert has no place for"
    if not callable(getattr(mlp, "act_fn", None)):
        return "its MLP has no activation named act_fn"
    if not compute:
        return None
    with torch.no_grad():
        x = torch.randn(3, mlp.gate_proj.in_features, generator=torch.Generator().manual_seed(0)).to(mlp.gate_proj.weight)
        by_hand = mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))
        if not torch.allclose(mlp(x), by_hand, rtol=1.0e-4, atol=1.0e-5):
            return "its MLP does not compute down_proj(act_fn(gate_proj(x)) * up_proj(x))"
    return None


class RoutedMLP(nn.Module):
    """A layer's own MLP, and beside it a router and ternary experts (see the module's notes)."""

    def __init__(self, shared: nn.Module, experts: int, top_k: int, packed: bool = False):
        super().__init__()
        hidden, size = shared.gate_proj.in_features, shared.gate_proj.out_features
        self.shared = shared
        self.router = nn.Linear(hidden, experts, bias=False)  # full precision: it is tiny, and it decides everything
        self.experts = nn.ModuleList(TernaryExpert(hidden, size, shared.act_fn, packed) for _ in range(experts))
        self.top_k = top_k
        self.logits = None  # the router's scores for the tokens last read: one row a token position

    def forward(self, x):
        # The router and the experts work in their own precision, which while they are
        # trained is 32 bits whatever the model beside them is stored in: an expert's
        # weights are rounded to three values from what training has added up, and 16
        # bits would lose most of each step.
        flat = x.reshape(-1, x.shape[-1]).to(self.router.weight.dtype)
        with torch.autocast(flat.device.type, enabled=False):  # which expert a token goes to is never decided in less
            self.logits = self.router(flat)
        # The weight of an expert is its share over all the experts, not over those chosen:
        # with one expert a token, a share over the chosen would always be 1 and teach the router nothing.
        share, chosen = self.logits.float().softmax(dim=-1).topk(self.top_k, dim=-1)
        added = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            rows, slot = (chosen == index).nonzero(as_tuple=True)
            if rows.numel():
                added.index_add_(0, rows, expert(flat[rows]).to(flat.dtype) * share[rows, slot].unsqueeze(-1).to(flat.dtype))
        return self.shared(x) + added.view_as(x).to(x.dtype)


def balance_loss(router_logits, mask, top_k: int):
    """How unevenly the routers spread the real tokens over their experts: 1.0 when every
    expert of every layer gets an equal share, more when some get most of them. For each
    layer it is experts x sum over experts of (share of tokens sent to it) x (mean router
    weight for it), as in the Switch Transformer; the layers are averaged."""
    real = None if mask is None else mask.reshape(-1).bool()
    total, layers = 0.0, 0
    for logits in router_logits:
        share = logits.float().softmax(dim=-1)
        if real is not None:
            share = share[real.to(share.device)]
        if not share.shape[0]:
            continue
        sent = F.one_hot(share.topk(top_k, dim=-1).indices, share.shape[-1]).sum(dim=1).float().mean(dim=0) / top_k
        total = total + share.shape[-1] * (sent * share.mean(dim=0)).sum()
        layers += 1
    return total / layers if layers else torch.zeros(())


class TernaryExpertsConfig(PretrainedConfig):
    """``base`` is the whole configuration of the dense model the experts were added to.
    The sizes a tool looks for (vocabulary, width, longest text) are repeated beside it."""

    model_type = MODEL_TYPE

    def __init__(
        self,
        base: Mapping[str, Any] | None = None,
        num_local_experts: int = 4,
        num_experts_per_tok: int = 1,
        router_aux_loss_coef: float = 0.01,
        output_router_logits: bool = False,
        packed: bool = False,
        precision: str | None = None,
        expert_layers: Sequence[int] | None = None,
        routers_started: bool = True,
        **kwargs: Any,
    ):
        self.base = dict(base or {})
        self.expert_layers = None if expert_layers is None else sorted(expert_layers)  # the layers with experts: None, all
        # False for a model made by ``upcycle_checkpoint`` and not trained yet: its routers
        # are as drawn, and training starts by centring them (X2).
        self.routers_started = routers_started
        self.packed = packed  # the experts are stored as two bits a weight: a model for running (``pack_model``)
        self.precision = precision  # of a packed model: what its full-precision parts are stored in
        self.num_local_experts = num_local_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.router_aux_loss_coef = router_aux_loss_coef
        self.output_router_logits = output_router_logits
        for key in ("vocab_size", "hidden_size", "num_hidden_layers", "max_position_embeddings"):
            kwargs.setdefault(key, self.base.get(key))
        for key in ("pad_token_id", "bos_token_id", "eos_token_id"):
            if self.base.get(key) is not None:
                kwargs.setdefault(key, self.base[key])
        # The embeddings are the dense model's, and tied or not inside it: nothing is tied at this level.
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)


def _layers(base: nn.Module):
    """The decoder layers of a causal language model in the ``transformers`` layout."""
    decoder = getattr(base, getattr(base, "base_model_prefix", "") or "model", None)
    layers = getattr(decoder, "layers", None)
    if layers is None or not len(layers) or not all(hasattr(layer, "mlp") for layer in layers):
        raise ValueError("its layers are not laid out as a list of blocks with an MLP each")
    return layers


class TernaryExpertsForCausalLM(PreTrainedModel):
    """The dense model, held whole as ``base``, with every layer's MLP replaced by a
    ``RoutedMLP`` that keeps it. ``base`` is an ordinary ``transformers`` model: its
    ``generate`` writes text with the experts in place."""

    config_class = TernaryExpertsConfig

    def __init__(self, config: TernaryExpertsConfig, base: nn.Module | None = None):
        super().__init__(config)
        if base is None:
            inner = dict(config.base)
            base = AutoModelForCausalLM.from_config(CONFIG_MAPPING[inner.pop("model_type")].from_dict(inner))
        self.base = base
        routed = []
        layers = _layers(base)
        if config.expert_layers is not None and layers_problem(config.expert_layers, len(layers)):
            raise ValueError(layers_problem(config.expert_layers, len(layers)))
        for index, layer in enumerate(layers):
            if config.expert_layers is not None and index not in config.expert_layers:
                continue
            trouble = mlp_problem(layer.mlp, compute=False)
            if trouble:
                raise ValueError(trouble)
            layer.mlp = RoutedMLP(layer.mlp, config.num_local_experts, config.num_experts_per_tok, config.packed)
            routed.append(layer.mlp)
        self._routed = routed  # a plain list: the modules are registered once, inside ``base``
        self.post_init()

    def _init_weights(self, module):
        """Nothing: the dense weights are loaded or handed over, and the new ones are set
        once by ``add_experts``, so loading can never be followed by a second initialisation."""

    def get_input_embeddings(self):
        return self.base.get_input_embeddings()

    def get_output_embeddings(self):
        return self.base.get_output_embeddings()

    def forward(self, input_ids=None, attention_mask=None, labels=None, inputs_embeds=None,
                output_router_logits=None, **more):  # fmt: skip
        output = self.base(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **more)
        routers = tuple(module.logits for module in self._routed)
        loss = balance = None
        if labels is not None:
            # The loss trained on is the language loss and a small pull towards an even load.
            balance = balance_loss(routers, attention_mask, self.config.num_experts_per_tok).to(output.logits.device)
            loss = next_token_loss(output.logits, labels) + self.config.router_aux_loss_coef * balance
        wanted = self.config.output_router_logits if output_router_logits is None else output_router_logits
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=balance, logits=output.logits,
                                         past_key_values=getattr(output, "past_key_values", None),
                                         router_logits=routers if wanted else None)  # fmt: skip


def add_experts(dense: nn.Module, *, experts: int, top_k: int = 1, init: str = "copy",
                router_aux_loss_coef: float = 0.01, seed: int = 0,
                layers: Sequence[int] | None = None) -> TernaryExpertsForCausalLM:  # fmt: skip
    """``dense`` with ternary experts beside every layer's MLP, or beside the MLP of each
    of ``layers`` (numbered from 0). ``dense`` itself becomes part of the result and must
    not be used on its own afterwards.

    Every expert starts as a copy of its layer's MLP. With ``init="zero"`` its output
    matrix is then set to zero, so the result computes what ``dense`` computed. The
    routers are new: their weights come from ``seed``."""
    if init not in INITS:
        raise ValueError(f"init must be one of {', '.join(INITS)}")
    for layer in _layers(dense):
        trouble = mlp_problem(layer.mlp)
        if trouble:
            raise ValueError(trouble)
    config = TernaryExpertsConfig(base=dense.config.to_dict(), num_local_experts=experts, num_experts_per_tok=top_k,
                                  router_aux_loss_coef=router_aux_loss_coef, expert_layers=layers)  # fmt: skip
    model = TernaryExpertsForCausalLM(config, base=dense)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for routed in model._routed:
            # On the device of the model they join, and in 32 bits whatever its precision is.
            routed.router.to(routed.shared.gate_proj.weight.device)
            routed.experts.to(routed.shared.gate_proj.weight.device)
            drawn = torch.randn(routed.router.weight.shape, generator=generator) * INITIALIZER_RANGE
            routed.router.weight.copy_(drawn)
            for expert in routed.experts:
                for name in PARTS:
                    getattr(expert, name).weight.copy_(getattr(routed.shared, name).weight)
                if init == "zero":
                    expert.down_proj.weight.zero_()
    return model


def load_model(path: str | Path) -> TernaryExpertsForCausalLM:
    """The model in ``path``. A packed model is loaded in the precision it was stored in.
    One that can still be trained has its routers and experts in 32 bits and the rest in
    the precision it was stored in, as it was saved."""
    try:
        precision = json.loads((Path(path) / "config.json").read_text(encoding="utf-8")).get("precision")
    except (OSError, ValueError, AttributeError):
        precision = None
    # The precision is set here, part by part, and not left to the library: the model
    # inside names a precision of its own in its configuration, which would otherwise win.
    if precision in PRECISIONS:
        return TernaryExpertsForCausalLM.from_pretrained(str(path), dtype=getattr(torch, precision)).to(getattr(torch, precision))
    # Loaded in 32 bits, which loses nothing, and the model's own weights then put back as they were stored.
    model = TernaryExpertsForCausalLM.from_pretrained(str(path), dtype=torch.float32)
    stored = _stored_precision(path) or torch.float32
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point():
            parameter.data = parameter.data.to(torch.float32 if is_added(name) else stored)
    return model


_SAFETENSORS_DTYPES = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def _stored_precision(path: str | Path):
    """The precision the model's own weights (not its routers' or experts') are stored in."""
    from safetensors import safe_open

    for file in sorted(Path(path).glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as weights:
            for name in weights.keys():
                kind = _SAFETENSORS_DTYPES.get(weights.get_slice(name).get_dtype())
                if kind is not None and not is_added(name):
                    return kind
    return None


def _is_expert_weight(name: str) -> bool:
    return ".mlp.experts." in name and name.endswith(".weight")


def memory(model: nn.Module) -> dict[str, int]:
    """The bytes the model's weights take in memory, on whatever device it is: its experts,
    and everything else. A weight shared by two layers (tied embeddings) is counted once."""
    sizes, seen = {"experts": 0, "rest": 0}, set()
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.data_ptr() in seen:
            continue
        seen.add(tensor.data_ptr())
        sizes["experts" if ".mlp.experts." in name else "rest"] += tensor.numel() * tensor.element_size()
    return sizes


def pack_model(source: str | Path, out_dir: str | Path, precision: str | None = None) -> dict[str, int]:
    """Write the model in ``source`` to ``out_dir`` for running: every expert weight as two
    bits (X6), everything else as it is, or in ``precision`` if one is given. Returns the
    bytes the stored weights of the experts and of the rest take, before and after.

    The packed model computes what the model it was made from computes; with a
    ``precision`` lower than the source's, as nearly as that precision allows. The
    weights are read one at a time, so packing needs the memory of the packed model, not
    of the trained one."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, out_dir = Path(source), Path(out_dir)
    if precision is not None and precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
    if not is_ternary_experts(source):
        raise ValueError(f"{source} is not a model with ternary experts: there is nothing in it to pack")
    described = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if described.get("packed"):
        raise ValueError(f"{source} is already packed")
    files = sorted(source.glob("*.safetensors"))
    if not files:
        raise ValueError(f"{source} holds no weights in the safetensors format, which is what a run writes")
    dtype = None if precision is None else getattr(torch, precision)
    state: dict[str, Any] = {}
    sizes = {"experts_before": 0, "experts_after": 0, "rest_before": 0, "rest_after": 0}
    for file in files:
        with safe_open(str(file), framework="pt") as weights:
            for name in weights.keys():
                tensor = weights.get_tensor(name)
                sizes["experts_before" if ".mlp.experts." in name else "rest_before"] += tensor.numel() * tensor.element_size()
                if _is_expert_weight(name):
                    stem = name[: -len("weight")]
                    state[stem + "packed"], scale = pack_ternary(tensor)
                    state[stem + "scale"] = scale
                else:
                    state[name] = tensor.to(dtype) if dtype is not None and tensor.is_floating_point() else tensor
    for name, tensor in state.items():
        sizes["experts_after" if ".mlp.experts." in name else "rest_after"] += tensor.numel() * tensor.element_size()
    # Everything in a packed model is in one precision: the one asked for, or the one the model's own weights are in.
    own = next(tensor.dtype for name, tensor in state.items() if tensor.is_floating_point() and not is_added(name))
    stored = precision or str(own).rsplit(".", 1)[-1]
    for name, tensor in state.items():
        if tensor.is_floating_point() and tensor.dtype != getattr(torch, stored):
            state[name] = tensor.to(getattr(torch, stored))
    out_dir.mkdir(parents=True, exist_ok=True)
    _packed_config(described, stored).save_pretrained(str(out_dir))
    save_file({name: tensor.contiguous() for name, tensor in state.items()}, str(out_dir / WEIGHT_FILE), metadata={"format": "pt"})
    _copy_the_rest(source, out_dir)
    del state
    load_model(out_dir)  # a packed model is not left behind unless it loads
    return sizes


def _packed_config(described: Mapping[str, Any], stored: str) -> TernaryExpertsConfig:
    """The configuration of a packed model whose full-precision parts are all in ``stored``."""
    described = {**described, "dtype": stored, "base": {**described["base"], "dtype": stored}}
    described.pop("torch_dtype", None)
    described["base"].pop("torch_dtype", None)
    config = TernaryExpertsConfig.from_dict({**described, "packed": True, "precision": stored})
    config.architectures = [TernaryExpertsForCausalLM.__name__]
    return config


def _copy_the_rest(source: Path, out_dir: Path) -> None:
    """The tokenizer, the model card and whatever else describes the model: every file but its weights and config."""
    for file in source.iterdir():
        weights = file.suffix in (".safetensors", ".bin", ".pt") or file.name in ("config.json", INDEX_FILE)
        if file.is_file() and not weights:
            shutil.copyfile(file, out_dir / file.name)


class _WeightFiles:
    """Writes weights to safetensors files of at most ``limit`` bytes, as they are given:
    what is held in memory is never more than one file's worth."""

    def __init__(self, out_dir: Path, limit: int):
        self.out_dir, self.limit = out_dir, limit
        self.pending: dict[str, Any] = {}
        self.size = self.total = 0
        self.files: list[list[str]] = []  # the names in each file written

    def add(self, name: str, tensor) -> int:
        size = tensor.numel() * tensor.element_size()
        if self.pending and self.size + size > self.limit:
            self.flush()
        self.pending[name] = tensor
        self.size += size
        self.total += size
        return size

    def flush(self) -> None:
        from safetensors.torch import save_file

        if self.pending:
            save_file({name: tensor.contiguous() for name, tensor in self.pending.items()},
                      str(self.out_dir / f"part-{len(self.files):05d}.safetensors"), metadata={"format": "pt"})  # fmt: skip
            self.files.append(list(self.pending))
            self.pending, self.size = {}, 0

    def close(self) -> int:
        """Give the files the names ``transformers`` reads them by. Returns how many there are."""
        self.flush()
        if len(self.files) == 1:
            os.replace(self.out_dir / "part-00000.safetensors", self.out_dir / WEIGHT_FILE)
            return 1
        where = {}
        for index, names in enumerate(self.files):
            file = f"model-{index + 1:05d}-of-{len(self.files):05d}.safetensors"
            os.replace(self.out_dir / f"part-{index:05d}.safetensors", self.out_dir / file)
            where.update(dict.fromkeys(names, file))
        index = {"metadata": {"total_size": self.total}, "weight_map": dict(sorted(where.items()))}
        (self.out_dir / INDEX_FILE).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        return len(self.files)


def upcycle_checkpoint(source: str | Path, out_dir: str | Path, *, experts: int, top_k: int = 1, init: str = "zero",
                       router_aux_loss_coef: float = 0.01, seed: int = 0, layers: Sequence[int] | None = None,
                       packed: bool = False, precision: str | None = None,
                       shard_bytes: int = SHARD_BYTES) -> dict[str, Any]:  # fmt: skip
    """Write the dense checkpoint in ``source`` to ``out_dir`` as a model with ternary
    experts, without training it and without loading it (X7).

    The result holds what ``add_experts`` makes of the same checkpoint, with the same
    arguments: the model's own weights as they are stored, a router for each layer given
    experts (drawn from ``seed``), and experts that are copies of their layer's MLP, with
    ``init="zero"`` (the default here) their output matrices at zero, so the model computes
    what the checkpoint computes. ``packed`` writes the experts as two bits a weight, for
    running; otherwise they are written in 32 bits, for training.

    The weights are read one at a time and written a file at a time, so this needs the
    memory of one weight file (``shard_bytes``), not of the model. Returns the bytes the
    experts and the rest take as stored, the layers given experts, and the number of files."""
    from safetensors import safe_open

    source, out_dir = Path(source), Path(out_dir)
    try:
        described = json.loads((source / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"no model in {source}: a model is a folder with a config.json") from None
    transform = {"experts": experts, "top_k": top_k, "init": init, "router_aux_loss_coef": router_aux_loss_coef}
    troubles = [config_problem(described)] + [said for _, said in transform_problems(transform)]
    if precision is not None and (not packed or precision not in PRECISIONS):
        troubles.append(f"a precision is for a packed model, and is one of {', '.join(PRECISIONS)}")
    files = sorted(source.glob("*.safetensors"))
    if not files:
        troubles.append(f"{source} holds no weights in the safetensors format")
    if any(troubles):
        raise ValueError(next(said for said in troubles if said))

    # What is there, before anything is written: every layer's MLP, and nothing a ternary expert has no place for.
    found: dict[int, dict[str, tuple[str, list[int]]]] = {}
    for file in files:
        with safe_open(str(file), framework="pt") as weights:
            for name in weights.keys():
                match = _MLP_WEIGHT.match(name)
                if match and match["what"] == "bias":
                    raise ValueError(f"its MLP's {match['part']} has a bias, which a ternary expert has no place for")
                if match:
                    found.setdefault(int(match["layer"]), {})[match["part"]] = (match["stem"], weights.get_slice(name).get_shape())
    count = described.get("num_hidden_layers")
    if not found or sorted(found) != list(range(count or len(found))) or any(set(parts) != set(PARTS) for parts in found.values()):
        raise ValueError("its layers are not laid out as a list of blocks with a gated MLP each (gate_proj, up_proj, down_proj)")
    if layers is not None and layers_problem(list(layers), len(found)):
        raise ValueError(layers_problem(list(layers), len(found)))
    chosen = sorted(found) if layers is None else sorted(layers)
    stored = precision or str(_stored_precision(source) or torch.float32).rsplit(".", 1)[-1]
    kind = getattr(torch, stored)

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = _WeightFiles(out_dir, shard_bytes)
    sizes: dict[str, Any] = {"experts": 0, "rest": 0}
    generator = torch.Generator().manual_seed(seed)
    for layer in chosen:  # in the order ``add_experts`` draws them, so the same seed gives the same routers
        stem, shape = found[layer]["gate_proj"]
        drawn = torch.randn((experts, shape[1]), generator=generator) * INITIALIZER_RANGE
        sizes["rest"] += writer.add(f"base.{stem}.router.weight", drawn.to(kind) if packed else drawn)
    for file in files:
        with safe_open(str(file), framework="pt") as weights:
            for name in sorted(weights.keys()):
                tensor = weights.get_tensor(name)
                match = _MLP_WEIGHT.match(name)
                own = tensor.to(kind) if packed and tensor.is_floating_point() else tensor
                if not match or int(match["layer"]) not in chosen:
                    sizes["rest"] += writer.add("base." + name, own)
                    continue
                stem, part = match["stem"], match["part"]
                sizes["rest"] += writer.add(f"base.{stem}.shared.{part}.weight", own)
                start = tensor.float()
                if init == "zero" and part == "down_proj":
                    start = torch.zeros_like(start)
                if packed:
                    codes, scale = pack_ternary(start)
                    scale = scale.to(kind)
                for expert in range(experts):  # each its own copy: a weight file holds no tensor twice
                    if packed:
                        sizes["experts"] += writer.add(f"base.{stem}.experts.{expert}.{part}.packed", codes.clone())
                        sizes["experts"] += writer.add(f"base.{stem}.experts.{expert}.{part}.scale", scale.clone())
                    else:
                        sizes["experts"] += writer.add(f"base.{stem}.experts.{expert}.{part}.weight", start.clone())
    sizes["files"] = writer.close()
    sizes["layers"] = chosen

    config = TernaryExpertsConfig(base=described, num_local_experts=experts, num_experts_per_tok=top_k,
                                  router_aux_loss_coef=router_aux_loss_coef, expert_layers=layers, routers_started=False)  # fmt: skip
    config.architectures = [TernaryExpertsForCausalLM.__name__]
    if packed:
        config = _packed_config(config.to_dict(), stored)
    config.save_pretrained(str(out_dir))
    _copy_the_rest(source, out_dir)
    if packed:
        load_model(out_dir)  # a packed model is small: it is not left behind unless it loads
    return sizes


def is_added(name: str) -> bool:
    """Whether the parameter called ``name`` belongs to a router or an expert."""
    return ".mlp.router." in name or ".mlp.experts." in name


ROUTER_START_BATCHES = 4  # the batches of training data new routers are centred on (X2)


def centre_routers(model: nn.Module, batches) -> None:
    """Make every router start by ignoring what all tokens share (X2).

    A new router's weights are random, and what it reads is mostly the same for every
    token: left alone, that shared part decides the expert, and how evenly a layer's
    tokens are spread at the start is luck of the seed. Each router's rows are made
    orthogonal to the mean of its inputs over ``batches`` (dicts with ``input_ids`` and
    ``attention_mask``; padding is not counted), so it starts from how tokens differ.
    Training changes the routers freely afterwards."""
    routed = model._routed
    sums: list[Any] = [None] * len(routed)
    keep: dict[str, Any] = {}

    def reader(index: int):
        def read(module, inputs, output):
            seen = inputs[0].detach().float()
            total = seen.reshape(-1, seen.shape[-1])[keep["real"].to(seen.device)].sum(0)
            sums[index] = total if sums[index] is None else sums[index] + total

        return read

    hooks = [layer.router.register_forward_hook(reader(index)) for index, layer in enumerate(routed)]
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in batches:
                keep["real"] = batch["attention_mask"].reshape(-1).bool()
                model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    finally:
        for hook in hooks:
            hook.remove()
        model.train(training)
    with torch.no_grad():
        for layer, shared in zip(routed, sums):
            if shared is None or not float(shared @ shared) > 0:
                continue
            weight = layer.router.weight
            shared = shared.to(weight.dtype)
            weight -= torch.outer(weight @ shared, shared) / (shared @ shared)


def train_only_experts(model: nn.Module) -> int:
    """Freeze everything the dense model had; leave the routers and experts trainable.
    Returns how many parameters are still trained."""
    trained = 0
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(is_added(name))
        trained += parameter.numel() if parameter.requires_grad else 0
    return trained


def register() -> bool:
    """Make ``AutoModelForCausalLM`` load a checkpoint with ternary experts. False, and
    nothing changed, if something else already answers to the name."""
    from transformers import AutoConfig

    try:
        AutoConfig.register(MODEL_TYPE, TernaryExpertsConfig)
    except ValueError:
        return False
    AutoModelForCausalLM.register(TernaryExpertsConfig, TernaryExpertsForCausalLM)
    return True
