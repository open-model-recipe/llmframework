"""Check ternary experts on this machine, and print a report to share.

    python scripts/ternary_experts_check.py                 # the device PyTorch would train on
    python scripts/ternary_experts_check.py --quick         # a smaller model, under a minute
    python scripts/ternary_experts_check.py --device cpu    # without a GPU (no GPU memory figures)
    python scripts/ternary_experts_check.py --experts 8     # more experts a layer (default 4)
    python scripts/ternary_experts_check.py --base-precision bfloat16 --autocast
                                                            # a model stored in 16 bits, as released
                                                            # models are, trained with autocast: bf16

With a dense model of its own made for the purpose (random weights), it:

1. adds ternary experts that start at zero, and checks the model still computes what
   the dense one did;
2. trains for a few steps twice, once with only the experts and routers trained and once
   with everything trained, and reports the time of a step and the peak GPU memory of each;
3. packs the trained model (experts as two bits a weight, the rest in 16 bits), loads
   it, and reports what the weights take in memory beside the unpacked model in 32 and
   in 16 bits, how closely the packed model agrees with the trained one, and how long
   it takes to read a batch.

It says nothing about how good such a model is: the weights are random. Nothing is
downloaded and nothing is kept. The report holds device and library names, sizes and
timings; no paths, user or host names.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

MIB = 2**20


def _train(torch, model, ids, steps: int, autocast: bool = False) -> dict:
    """A few steps on one batch, with whatever of the model is marked as trained."""
    model.train()
    trained = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=1.0e-3)
    cuda = ids.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    losses, times = [], []
    for _ in range(steps):
        started = time.perf_counter()
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=autocast):
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss
        loss = loss.float()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
        losses.append(float(loss.detach()))
    later = sorted(times[1:] or times)
    return {
        "weights_trained": sum(parameter.numel() for parameter in trained),
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
        "seconds_per_step": round(later[len(later) // 2], 4),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / MIB, 1) if cuda else None,
    }


def _read(torch, model, ids) -> tuple[dict, object]:
    """Read one batch: the time it takes, the peak GPU memory, and what was predicted."""
    model.eval()
    cuda = ids.device.type == "cuda"
    with torch.no_grad():
        model(input_ids=ids)  # the first pass pays for one-off set-up
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        logits = model(input_ids=ids).logits
        if cuda:
            torch.cuda.synchronize()
    return {"seconds": round(time.perf_counter() - started, 4),
            "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / MIB, 1) if cuda else None}, logits.float().cpu()  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="auto", help="auto (default), cpu or cuda")
    parser.add_argument("--quick", action="store_true", help="a smaller model and fewer steps")
    parser.add_argument("--experts", type=int, default=4, help="experts added to every layer (default 4)")
    parser.add_argument("--base-precision", default="float32", choices=("float32", "bfloat16", "float16"),
                        help="the precision the model's own weights are in (default float32); released models are in 16 bits")
    parser.add_argument("--autocast", action="store_true", help="train with autocast: bf16")
    args = parser.parse_args()

    report: dict = {"python": platform.python_version(), "system": platform.system(), "cases": {}}
    try:
        import torch
        import transformers

        from llmframework.backends import ternary_experts as te
        from llmframework.devices import device_problem
    except Exception as error:  # noqa: BLE001
        report["problem"] = f"PyTorch, transformers or llmframework could not be loaded: {type(error).__name__}: {error}"
        print(json.dumps(report, indent=2))
        return 1
    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() and device_problem(torch, "cuda") is None else "cpu"
    else:
        device = args.device
        problem = device_problem(torch, device)
        if problem:
            report["problem"] = problem
            print(json.dumps(report, indent=2))
            return 1
    report.update(torch=torch.__version__, transformers=importlib.metadata.version("transformers"), device=device,
                  gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)  # fmt: skip

    width, layers, length, batch, steps = (128, 2, 64, 4, 4) if args.quick else (768, 8, 256, 4, 8)
    shape = dict(vocab_size=8192, hidden_size=width, intermediate_size=4 * width, num_hidden_layers=layers,
                 num_attention_heads=8, num_key_value_heads=8, max_position_embeddings=1024)  # fmt: skip
    report["model"] = {"architecture": "llama", **shape, "experts": args.experts, "batch": batch, "tokens": length, "steps": steps,
                       "base_precision": args.base_precision, "autocast": args.autocast}  # fmt: skip
    ids = torch.randint(3, shape["vocab_size"], (batch, length), generator=torch.Generator().manual_seed(1)).to(device)

    def dense():
        torch.manual_seed(0)
        return transformers.LlamaForCausalLM(transformers.LlamaConfig(**shape)).to(getattr(torch, args.base_precision))

    def with_experts(init: str):
        return te.add_experts(dense(), experts=args.experts, init=init, seed=1).to(device)

    def case(name: str, run) -> None:
        try:
            report["cases"][name] = {"ok": True, **run()}
        except Exception as error:  # noqa: BLE001
            report["cases"][name] = {"ok": False, "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=4)}
        if device == "cuda":
            torch.cuda.empty_cache()

    def unchanged() -> dict:
        plain = dense().to(device)
        _, before = _read(torch, plain, ids)
        del plain
        model = with_experts("zero")
        _, after = _read(torch, model, ids)
        sizes = te.memory(model)
        return {"largest_difference_from_the_dense_model": float((before - after).abs().max()),
                "dense_weights": sum(p.numel() for n, p in model.named_parameters() if not te.is_added(n)),
                "added_weights": sum(p.numel() for n, p in model.named_parameters() if te.is_added(n)),
                "experts_in_memory_mib": round(sizes["experts"] / MIB, 1), "rest_in_memory_mib": round(sizes["rest"] / MIB, 1)}  # fmt: skip

    def experts_only() -> dict:
        model = with_experts("copy")
        te.train_only_experts(model)
        return _train(torch, model, ids, steps, args.autocast)

    def everything() -> dict:
        return _train(torch, with_experts("copy").float(), ids, steps, args.autocast)  # trained weights are held in 32 bits

    def packed() -> dict:
        with tempfile.TemporaryDirectory(prefix="llmframework-") as work:
            model = with_experts("copy")
            te.train_only_experts(model)
            _train(torch, model, ids, steps, args.autocast)  # so that what is packed is not what it started as
            as_trained, expected = _read(torch, model, ids)
            full = te.memory(model)
            model.cpu().save_pretrained(str(Path(work) / "trained"))
            del model
            sixteen = args.base_precision != "float32"  # a model stored in 16 bits is packed as it is
            te.pack_model(Path(work) / "trained", Path(work) / "packed", precision="float16" if device == "cuda" and not sixteen else None)
            small = te.load_model(Path(work) / "packed").to(device)
            sizes = te.memory(small)
            reading, found = _read(torch, small, ids)
        return {
            "experts_in_memory_mib": {"as_trained_32_bit": round(full["experts"] / MIB, 1), "at_16_bit": round(full["experts"] / 2 / MIB, 1),
                                      "packed": round(sizes["experts"] / MIB, 1)},  # fmt: skip
            "rest_in_memory_mib": {"as_trained": round(full["rest"] / MIB, 1), "packed_model": round(sizes["rest"] / MIB, 1)},
            "packed_experts_over_16_bit_experts": round(sizes["experts"] / (full["experts"] / 2), 4),
            "same_next_token_as_the_trained_model": round(float((found.argmax(-1) == expected.argmax(-1)).float().mean()), 4),
            "largest_difference_from_the_trained_model": round(float((found - expected).abs().max()), 5),
            "reading_a_batch": {"as_trained": as_trained, "packed": reading},
        }

    case("experts_that_start_at_zero_change_nothing", unchanged)
    case("training_the_experts_alone", experts_only)
    case("training_everything", everything)
    case("packed_for_running", packed)

    print(json.dumps(report, indent=2))
    return 0 if all(result["ok"] for result in report["cases"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
