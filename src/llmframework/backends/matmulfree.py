"""The MatMul-free language model (``docs/SPEC.md`` §3.4, Q1–Q5), in plain PyTorch.

The architecture is that of Zhu et al., "Scalable MatMul-free Language Modeling" (2024),
as released in ``ridgerchu/matmulfreellm`` (Apache-2.0): every linear layer has ternary
weights and 8-bit inputs, and a recurrent unit takes the place of attention. This is an
independent implementation with the same parameters under the same names, so a
checkpoint of one loads in the other (``model_type: hgrn_bit``).

Why it is here as well as there: their package runs only on a CUDA GPU with Triton, and
cannot be imported without them. This one needs PyTorch alone, so a MatMul-free model
can be built, trained and tested anywhere; ``kernels()`` hands the work to their package
where it is installed and works, because its GPU kernels are faster.

Training keeps every weight in full precision and quantises on the fly (the
straight-through estimator), which is why such a model is trained in full and never
with an adapter: an adapter's weights would not be ternary once merged.

This module imports PyTorch: import it only where a model is needed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

MODEL_TYPE = "hgrn_bit"
OWN, THEIRS = "llmframework", "mmfreelm"
KERNELS = ("auto", OWN, THEIRS)
# The eps their fused kernel normalises a layer's input with, whatever the layer stores.
INPUT_EPS = 1.0e-6


def intermediate_size(hidden_size: int, hidden_ratio: float) -> int:
    """The width of the MLP when a config leaves it out: two thirds of ``ratio`` times
    the hidden size, rounded up to a multiple of 256."""
    return 256 * ((int(hidden_size * hidden_ratio * 2 / 3) + 255) // 256)


class HGRNBitConfig(PretrainedConfig):
    """Every field their config has, with their defaults, so a config written by either
    reads the same in both."""

    model_type = MODEL_TYPE

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 2048,
        num_hidden_layers: int = 24,
        attn_mode: str = "fused_recurrent",
        num_heads: int = 1,
        expand_ratio: int = 1,
        use_short_conv: bool = False,
        conv_size: int = 4,
        share_conv_kernel: bool = True,
        use_lower_bound: bool = True,
        hidden_ratio: int = 4,
        intermediate_size: int | None = None,
        hidden_act: str = "swish",
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1.0e-6,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_cross_entropy: bool = True,
        **kwargs: Any,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.attn_mode = attn_mode
        self.num_heads = num_heads
        self.expand_ratio = expand_ratio
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.share_conv_kernel = share_conv_kernel
        self.use_lower_bound = use_lower_bound
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.fuse_cross_entropy = fuse_cross_entropy
        super().__init__(pad_token_id=pad_token_id, bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)  # fmt: skip


def config_problem(config: Mapping[str, Any]) -> str | None:
    """Why this implementation cannot run a model with ``config``; None if it can."""
    if config.get("use_short_conv"):
        return "a MatMul-free model with use_short_conv is not supported"
    if config.get("expand_ratio", 1) != 1:
        return "a MatMul-free model with an expand_ratio other than 1 is not supported"
    if config.get("tie_word_embeddings"):
        return "a MatMul-free model cannot tie its output layer to its embeddings: the output layer is quantised"
    return None


# ------------------------------------------------------------------------- the layers


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def quantise_weight(weight):
    """Ternary: each weight is -1, 0 or 1 times the mean size of the layer's weights."""
    scale = 1.0 / weight.abs().mean().clamp(min=1.0e-5)
    return (weight * scale).round().clamp(-1, 1) / scale


def quantise_input(x):
    """8-bit: 256 levels spread over the largest value of each position."""
    scale = 127.0 / x.abs().amax(-1, keepdim=True).clamp(min=1.0e-5)
    scaled = x * scale
    whole = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)  # halves round away from zero, as their kernel does
    return whole.clamp(-128, 127) / scale


class BitLinear(nn.Linear):
    """A linear layer with ternary weights and 8-bit inputs, and no bias. Its input is
    normalised first. The weights it stores and trains are full precision: what it
    computes with is their quantised form, and gradients pass as if nothing was
    quantised (the straight-through estimator)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)
        self.norm = RMSNorm(in_features, INPUT_EPS)

    def forward(self, x):
        x = self.norm(x)
        x = x + (quantise_input(x) - x).detach()
        weight = self.weight + (quantise_weight(self.weight) - self.weight).detach()
        return F.linear(x, weight)


def _scan(decay, x, start=None):
    """``h[t] = decay[t] * h[t-1] + x[t]`` along dimension 1, for every t at once.

    Each round joins what every position knows about the ``step`` positions before it
    with what the position ``step`` back knows, so the whole sequence takes
    log2(length) rounds of whole-tensor arithmetic and no loop over time. Only
    products of ``decay`` are formed, never a quotient, so it is as stable as stepping."""
    a, b, step = decay, x, 1
    while step < x.shape[1]:
        b = torch.cat([b[:, :step], a[:, step:] * b[:, :-step] + b[:, step:]], dim=1)
        a = torch.cat([a[:, :step], a[:, step:] * a[:, :-step]], dim=1)
        step *= 2
    return b if start is None else b + a * start.unsqueeze(1)


class _Recurrence(torch.autograd.Function):
    """The recurrence with its gradient written out, so that training keeps one tensor
    for it, not one for every round of the scan."""

    @staticmethod
    def forward(ctx, decay, x, start):
        h = _scan(decay, x, start)
        ctx.save_for_backward(decay, h, start)
        return h

    @staticmethod
    def backward(ctx, grad):
        decay, h, start = ctx.saved_tensors
        # g[t] = grad[t] + decay[t+1] * g[t+1]: the same recurrence, run backwards in time.
        later = torch.cat([decay[:, 1:], torch.zeros_like(decay[:, :1])], dim=1)
        g = _scan(later.flip(1), grad.flip(1)).flip(1)
        before = torch.cat([start.unsqueeze(1), h[:, :-1]], dim=1)
        return g * before, g, decay[:, 0] * g[:, 0]


def recurrence(decay, x, start=None):
    """``h[t] = decay[t] * h[t-1] + x[t]``, with ``h[-1] = start`` (zeros if None)."""
    if start is None:
        start = torch.zeros_like(x[:, 0])
    return _Recurrence.apply(decay, x, start)


class RMSNormSwishGate(nn.Module):
    """``norm(x) * weight * silu(gate)``."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x, gate):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight * F.silu(gate)


class HGRNBitAttention(nn.Module):
    """What stands where attention would: each unit of the hidden state keeps a running
    value, forgetting a learnt share of it at every token and taking in the rest. It
    mixes tokens with no token-by-token products, and looks only backwards."""

    def __init__(self, config: HGRNBitConfig):
        super().__init__()
        size = config.hidden_size
        self.i_proj = BitLinear(size, size)
        self.f_proj = BitLinear(size, size)
        self.g_proj = BitLinear(size, size)
        self.g_norm = RMSNormSwishGate(size, config.rms_norm_eps)
        self.o_proj = BitLinear(size, size)

    def forward(self, x, mask=None, lower_bound=None, state=None):
        forget = self.f_proj(x).sigmoid()
        if lower_bound is not None:  # deeper layers may forget less: they keep longer memories
            forget = lower_bound + (1 - lower_bound) * forget
        taken = F.silu(self.i_proj(x)) * (1 - forget)
        if mask is not None:
            taken = taken * mask.unsqueeze(-1)
        h = recurrence(forget, taken, state)
        return self.o_proj(self.g_norm(self.g_proj(x), h)), h[:, -1]


class HGRNBitMLP(nn.Module):
    def __init__(self, config: HGRNBitConfig):
        super().__init__()
        width = config.intermediate_size or intermediate_size(config.hidden_size, config.hidden_ratio)
        self.gate_proj = BitLinear(config.hidden_size, 2 * width)
        self.down_proj = BitLinear(width, config.hidden_size)

    def forward(self, x):
        gate, y = self.gate_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * y)


class HGRNBitBlock(nn.Module):
    def __init__(self, config: HGRNBitConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = HGRNBitAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = HGRNBitMLP(config)

    def forward(self, x, mask=None, lower_bound=None, state=None):
        mixed, state = self.attn(self.attn_norm(x), mask, lower_bound, state)
        x = x + mixed
        return x + self.mlp(self.mlp_norm(x)), state


class HGRNBitPreTrainedModel(PreTrainedModel):
    config_class = HGRNBitConfig
    base_model_prefix = "model"
    _no_split_modules = ["HGRNBitBlock"]

    def _init_weights(self, module):
        """Nothing: the weights are set once, when the model is built (``_start``), so
        that loading a checkpoint can never be followed by a second initialisation."""


class HGRNBitModel(HGRNBitPreTrainedModel):
    def __init__(self, config: HGRNBitConfig):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        if config.use_lower_bound:
            self.lower_bounds = nn.Parameter(torch.zeros(config.num_hidden_layers, config.hidden_size))
        self.layers = nn.ModuleList(HGRNBitBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, states=None):
        hidden = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        mask = None if attention_mask is None else attention_mask.to(hidden.dtype)
        bounds = None
        if self.config.use_lower_bound:
            # A share of 1 for each layer above the first, handed out over the layers: the
            # first layer has no bound, and each layer's is the sum of the shares up to it.
            share = self.lower_bounds.softmax(0)
            bounds = share.cumsum(0) - share[0]
        after = []
        for index, layer in enumerate(self.layers):
            bound = bounds[index] if bounds is not None and index > 0 else None
            hidden, state = layer(hidden, mask, bound, None if states is None else states[index])
            after.append(state)
        return self.norm(hidden), tuple(after)


def next_token_loss(logits, labels):
    """Cross entropy of each position's prediction against the token after it; a label
    of -100 is not scored."""
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), ignore_index=-100)


class HGRNBitForCausalLM(HGRNBitPreTrainedModel, GenerationMixin):
    def __init__(self, config: HGRNBitConfig):
        trouble = config_problem(config.to_dict())
        if trouble:
            raise ValueError(trouble)
        super().__init__(config)
        self.model = HGRNBitModel(config)
        self.lm_head = BitLinear(config.hidden_size, config.vocab_size)
        self.post_init()
        self._start()

    def _start(self) -> None:
        """The starting weights: small random numbers, with the layers that write into
        the residual stream scaled down by the depth, as in their release."""
        config = self.config
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Embedding):
                    nn.init.normal_(module.weight, mean=0.0, std=config.initializer_range)
                    if module.padding_idx is not None:
                        module.weight[module.padding_idx].zero_()
                elif isinstance(module, BitLinear):
                    nn.init.normal_(module.weight, mean=0.0, std=config.initializer_range)
            for block in self.model.layers:
                for layer in (block.attn.i_proj, block.attn.f_proj, block.attn.g_proj, block.attn.o_proj):
                    nn.init.xavier_uniform_(layer.weight, gain=2**-2.5)
                for layer in (block.attn.o_proj, block.mlp.down_proj):
                    layer.weight.div_(math.sqrt(2 * config.num_hidden_layers))

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, attention_mask=None, labels=None, inputs_embeds=None, past_key_values=None,
                use_cache=None, **_: Any):  # fmt: skip
        """``past_key_values`` is the state each layer was left in (a tuple, one tensor a
        layer); with it, only the tokens after those already read are given."""
        hidden, states = self.model(input_ids, attention_mask, inputs_embeds, past_key_values)
        logits = self.lm_head(hidden)
        loss = None if labels is None else next_token_loss(logits, labels)
        keep = self.config.use_cache if use_cache is None else use_cache
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=states if keep and not self.training else None)

    @torch.no_grad()
    def continue_text(self, input_ids, max_new_tokens: int = 32):
        """The tokens given, followed by the likeliest next token, ``max_new_tokens``
        times over: enough to see what a model has learnt. Each token costs the same,
        however long the text, because a layer's state is all it carries forward."""
        output = self(input_ids, use_cache=True)
        for _ in range(max_new_tokens):
            following = output.logits[:, -1:].argmax(-1)
            input_ids = torch.cat([input_ids, following], dim=1)
            output = self(following, past_key_values=output.past_key_values, use_cache=True)
        return input_ids


# ---------------------------------------------------------------- which implementation

_UPSTREAM: tuple[Any, str | None] | None = None


def _their_class() -> tuple[Any, str | None]:
    """Their model class with this module's loss, or None and why it cannot be used.

    Their package cannot be imported without Triton and a CUDA build of PyTorch, and may
    not match the libraries installed here, so every way it can fail is an answer."""
    global _UPSTREAM
    if _UPSTREAM is not None:
        return _UPSTREAM
    if not torch.cuda.is_available():
        _UPSTREAM = (None, "its kernels run only on a CUDA GPU")
        return _UPSTREAM
    try:
        from mmfreelm.models import HGRNBitForCausalLM as Theirs
    except Exception as error:  # noqa: BLE001 - an import that fails in any way is "not usable here"
        missing = isinstance(error, ModuleNotFoundError) and error.name == "mmfreelm"
        _UPSTREAM = (None, "it is not installed" if missing else f"it could not be loaded ({type(error).__name__}: {error})")
        return _UPSTREAM

    class Fast(Theirs):
        def forward(self, input_ids=None, attention_mask=None, labels=None, **more: Any):
            # Their own loss is a kernel that changes the logits in place; this one is
            # the same sum, and the same as the other implementation's.
            output = super().forward(input_ids=input_ids, attention_mask=attention_mask, **more)
            if labels is not None:
                output.loss = next_token_loss(output.logits, labels)
            return output

    Fast.__name__ = Fast.__qualname__ = "HGRNBitForCausalLM"  # the name a saved config records
    try:  # a model of a few hundred weights, one step forwards and back: do the kernels work here?
        config = HGRNBitConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, max_position_embeddings=32)
        trial = Fast(Theirs.config_class(**config.to_diff_dict())).cuda()
        ids = torch.arange(16, device="cuda").remainder(64).reshape(2, 8)
        loss = trial(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss
        loss.backward()
        if not math.isfinite(float(loss.detach())):
            raise ValueError("its loss on a trial model was not a number")
    except Exception as error:  # noqa: BLE001
        _UPSTREAM = (None, f"its kernels did not run here ({type(error).__name__}: {error})")
        return _UPSTREAM
    _UPSTREAM = (Fast, None)
    return _UPSTREAM


def kernels(wanted: str = "auto", device: Any = None) -> tuple[str, str | None]:
    """Which implementation runs a MatMul-free model: ``mmfreelm`` (their GPU kernels)
    or ``llmframework`` (this module), and for the latter why the faster one is not used.

    ``auto`` takes theirs where it is installed, the device is a CUDA GPU and a trial
    step works; ``mmfreelm`` insists on it and raises ``ValueError`` saying what is
    wrong; ``llmframework`` never looks for it."""
    if wanted not in KERNELS:
        raise ValueError(f"matmulfree_kernels must be one of {', '.join(KERNELS)}")
    if wanted == OWN:
        return OWN, None
    on_gpu = device is None or torch.device(device).type == "cuda"
    reason = None if on_gpu else "the run is not on a CUDA GPU"
    if reason is None:
        reason = _their_class()[1]
    if reason is None:
        return THEIRS, None
    if wanted == THEIRS:
        raise ValueError(f"the mmfreelm kernels cannot be used: {reason}")
    return OWN, reason


def _class(implementation: str):
    return _their_class()[0] if implementation == THEIRS else HGRNBitForCausalLM


def new_model(config: Mapping[str, Any], implementation: str = OWN):
    """A model with starting weights. They depend on the implementation as well as the
    seed: the two draw their random numbers in a different order."""
    cls = _class(implementation)
    return cls(cls.config_class(**config))


def load_model(path: str | Path, implementation: str = OWN):
    return _class(implementation).from_pretrained(str(path))


def is_matmulfree(directory: str | Path) -> bool:
    """Whether the checkpoint in ``directory`` is a MatMul-free model, by its config."""
    try:
        return json.loads((Path(directory) / "config.json").read_text(encoding="utf-8")).get("model_type") == MODEL_TYPE
    except (OSError, ValueError, AttributeError):
        return False


def register() -> bool:
    """Make ``AutoModelForCausalLM`` load a MatMul-free checkpoint with this module's
    classes. False, and nothing changed, if their package already answers to the name."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    try:
        AutoConfig.register(MODEL_TYPE, HGRNBitConfig)
    except ValueError:
        return False
    AutoModel.register(HGRNBitConfig, HGRNBitModel)
    AutoModelForCausalLM.register(HGRNBitConfig, HGRNBitForCausalLM)
    return True
