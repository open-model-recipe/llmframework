"""Check MatMul-free models on this machine, and print a report to share.

    python scripts/matmulfree_check.py                       # the device PyTorch would train on
    python scripts/matmulfree_check.py --quick               # a smaller model, under a minute
    python scripts/matmulfree_check.py --device cpu          # without a GPU
    python scripts/matmulfree_check.py --checkpoint DIR      # also read a released model in DIR

A MatMul-free model can be run by two pieces of code: this project's own, which needs
PyTorch alone, and the GPU kernels of the model's authors (mmfreelm), which are faster
and are used wherever they work. This script says which of the two this machine can
use and why, and then, with a model of its own made for the purpose (random weights):

1. trains it for a few steps with this project's code, and times a step;
2. where the authors' kernels work: gives them the same weights, compares what the two
   compute for the same tokens, trains with them too, and says how much faster they are;
3. with --checkpoint: loads a released model (a folder with config.json, the weights and
   tokenizer.json, such as ridger/MMfreeLM-370M downloaded with `hf download`), says
   what it predicts, and where both pieces of code run, how closely they agree on it.

Nothing is downloaded and nothing is kept. The report holds device and library names,
sizes and timings; no paths, user or host names.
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


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _steps(torch, model, ids, steps: int, learning_rate: float) -> dict:
    """Train for ``steps`` steps on one batch: the loss must fall, and a step is timed."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses, times = [], []
    cuda = ids.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        started = time.perf_counter()
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
        losses.append(float(loss.detach()))
    later = sorted(times[1:] or times)  # the first step pays for compiling and warming up
    return {
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
        "loss_fell": losses[-1] < losses[0],
        "first_step_seconds": round(times[0], 3),
        "seconds_per_step": round(later[len(later) // 2], 4),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if cuda else None,
    }


def _agreement(torch, ours, theirs, ids) -> dict:
    """How far apart the two implementations' predictions are for the same weights and tokens."""
    ours.eval()
    theirs.eval()
    with torch.no_grad():
        a = ours(input_ids=ids).logits.float()
        b = theirs(input_ids=ids).logits.float()
    return {
        "largest_difference": round(float((a - b).abs().max()), 6),
        "relative_to_size": round(float((a - b).abs().max() / a.abs().max().clamp(min=1e-9)), 6),
        "same_next_token": round(float((a.argmax(-1) == b.argmax(-1)).float().mean()), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="auto", help="auto (default), cpu or cuda")
    parser.add_argument("--quick", action="store_true", help="a smaller model and fewer steps")
    parser.add_argument("--checkpoint", metavar="DIR", help="a released MatMul-free model, to load and compare on")
    args = parser.parse_args()

    report: dict = {"python": platform.python_version(), "system": platform.system(), "cases": {}}
    try:
        import torch

        from llmframework.backends import matmulfree
        from llmframework.devices import device_problem
    except Exception as error:  # noqa: BLE001
        report["problem"] = f"PyTorch or llmframework could not be loaded: {type(error).__name__}: {error}"
        print(json.dumps(report, indent=2))
        return 1

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() and device_problem(torch, "cuda") is None else "cpu"
    else:
        device = args.device
        problem = device_problem(torch, device)
        if problem:
            report["problem"] = problem
            print(json.dumps(report, indent=2))
            return 1
    report.update(
        torch=torch.__version__, transformers=_version("transformers"), triton=_version("triton") or _version("triton-windows"),
        mmfreelm=_version("mmfreelm"), device=device, gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
    )  # fmt: skip
    chosen, why = matmulfree.kernels("auto", device)
    report["kernels"] = {"used_for_training": chosen, "why_not_mmfreelm": why}

    size = {"vocab_size": 4096, "hidden_size": 128 if args.quick else 512, "num_hidden_layers": 2 if args.quick else 6,
            "max_position_embeddings": 1024}  # fmt: skip
    length, batch, steps = (128, 4, 6) if args.quick else (512, 4, 12)
    report["model"] = {**size, "batch": batch, "tokens": length, "steps": steps}
    torch.manual_seed(0)
    ids = torch.randint(3, size["vocab_size"], (batch, length), device=device)

    with tempfile.TemporaryDirectory(prefix="llmframework-") as work:
        try:
            torch.manual_seed(0)
            ours = matmulfree.new_model(size, matmulfree.OWN)
            ours.save_pretrained(work)  # before training: the same starting weights for both
            parameters = sum(p.numel() for p in ours.parameters())
            report["model"]["parameters"] = parameters
            report["cases"]["llmframework"] = {"ok": True, **_steps(torch, ours.to(device), ids, steps, 4.0e-3)}
        except Exception as error:  # noqa: BLE001
            report["cases"]["llmframework"] = {"ok": False, "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=4)}

        if chosen == matmulfree.THEIRS:
            try:
                theirs = matmulfree.load_model(work, matmulfree.THEIRS).to(device)
                fresh = matmulfree.load_model(work, matmulfree.OWN).to(device)
                case = {"ok": True, "agreement_on_the_same_weights": _agreement(torch, fresh, theirs, ids)}
                case.update(_steps(torch, theirs, ids, steps, 4.0e-3))
                own = report["cases"]["llmframework"].get("seconds_per_step")
                if own and case["seconds_per_step"]:
                    case["times_faster_than_llmframework"] = round(own / case["seconds_per_step"], 2)
                report["cases"]["mmfreelm"] = case
            except Exception as error:  # noqa: BLE001
                report["cases"]["mmfreelm"] = {"ok": False, "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=4)}
        else:
            report["cases"]["mmfreelm"] = {"ok": None, "skipped": why}

    if args.checkpoint:
        try:
            folder = Path(args.checkpoint)
            if not matmulfree.is_matmulfree(folder):
                raise ValueError("not a MatMul-free model: its config.json does not say model_type hgrn_bit")
            import tokenizers

            tokenizer = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
            text = "In a shocking finding, scientists discovered a herd of unicorns living in a remote valley."
            encoded = torch.tensor([tokenizer.encode(text).ids], device=device)
            ours = matmulfree.load_model(folder, matmulfree.OWN).to(device).eval()
            with torch.no_grad():
                loss = float(ours(input_ids=encoded, labels=encoded).loss)
                continued = ours.continue_text(encoded[:, :8], max_new_tokens=12)
            case = {
                "ok": True,
                "parameters": sum(p.numel() for p in ours.parameters()),
                # A trained model finds ordinary English far likelier than chance: chance is ln(vocabulary), about 10.4.
                "loss_on_a_sentence": round(loss, 4),
                "continues_the_sentence_with": tokenizer.decode(continued[0, 8:].tolist()),
            }
            if chosen == matmulfree.THEIRS:
                theirs = matmulfree.load_model(folder, matmulfree.THEIRS).to(device)
                case["agreement_with_mmfreelm"] = _agreement(torch, ours, theirs, encoded)
            report["cases"]["checkpoint"] = case
        except Exception as error:  # noqa: BLE001
            report["cases"]["checkpoint"] = {"ok": False, "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=4)}

    print(json.dumps(report, indent=2))
    return 0 if all(case.get("ok") is not False for case in report["cases"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
