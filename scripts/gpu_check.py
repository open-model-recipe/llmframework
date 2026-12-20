"""Check the parts of llmframework that need a GPU, and print a report to share.

    python scripts/gpu_check.py                 # on a machine with a CUDA GPU
    python scripts/gpu_check.py --quick         # smaller sizes, a minute or so
    python scripts/gpu_check.py --device cpu    # dry run without a GPU (no memory figures)

Two things are checked:

1. The calibration benchmark. It measures a copy of a model 2, 4 and 6 layers deep and
   extrapolates to the full depth. Here the full depth is then measured for real, so the
   report shows how far the extrapolated step time and peak memory were from the truth.
2. The reference backend on the GPU: a small model trained from scratch and then tuned
   with LoRA, a probe, a repeat run (is it reproducible?) and a crash-and-resume run.

Nothing is downloaded and nothing is kept: all work happens in a temporary directory.
The report holds device and library names, sizes and timings; no paths, user or host names.

If PyTorch cannot be loaded or cannot use the GPU, the script says why and what to change
instead of running. The README's "Checking a GPU" section covers the same cases, including
how to run this in a container when Windows blocks PyTorch.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

GIB = 1024**3


def _round(value, digits=4):
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {key: _round(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(item, digits) for item in value]
    return value


def _relative(predicted, measured):
    return None if not measured or predicted is None else (predicted - measured) / measured


# ----------------------------------------------------------------------------- calibration


def check_calibration(case: dict, sizes: dict, device: str) -> dict:
    """Extrapolate from shallow copies, then measure the full depth and compare."""
    import torch

    from llmframework import benchmark
    from llmframework.estimate import RUNTIME_GIB, Workload, estimate

    depth = sizes["depth"]
    workload = Workload(
        params=1.0, train_tokens=1.0, seq_len=sizes["seq_len"], batch_size=sizes["batch_size"],
        d_model=sizes["d_model"], n_layers=depth, method=case["method"],
        grad_checkpointing=case.get("grad_checkpointing", False),
    )  # fmt: skip
    hardware = benchmark.detect_hardware(device)
    options = dict(device=device, steps=sizes["steps"], warmup=3, time_limit=sizes["time_limit"])
    shallow = benchmark.run(workload, hardware, depths=(2, 4, 6), **options)
    report = {
        "case": case["name"],
        "shallow": [dataclasses.asdict(m) for m in sorted(shallow.measurements, key=lambda m: m.layers)],
        "shallow_ran_out_of_memory_at": shallow.exceeded_at,
        "timing_error": shallow.timing_error if shallow.has_throughput else None,
    }
    if shallow.exceeded_at is not None:
        return report
    deep_run = benchmark.run(workload, hardware, depths=(depth // 2, depth), **options)
    report["deep_ran_out_of_memory_at"] = deep_run.exceeded_at
    deep = next((m for m in deep_run.measurements if m.layers == depth), None)
    if deep is None:
        return report
    report["deep"] = dataclasses.asdict(deep)

    layers = [m.layers for m in shallow.measurements]
    line = statistics.linear_regression(layers, [m.seconds_per_step for m in shallow.measurements])
    by_line = line.intercept + line.slope * depth
    report["seconds_per_step"] = {
        "measured": deep.seconds_per_step,
        "per_layer": shallow.seconds_per_layer_step,
        "fixed": shallow.fixed_seconds_per_step,
        "straight_line": by_line,
        "straight_line_error": _relative(by_line, deep.seconds_per_step),
    }
    # What the estimator itself says for this exact model, from the shallow copies alone.
    # Parameter counts are exact: they are linear in depth, so two tiny copies give them.
    shape, counts = benchmark.shape_of(workload), []
    for layers in (1, 2):
        model, _ = benchmark._build(shape, layers, torch, half=False)
        parameters = list(model.parameters())
        counts.append((sum(p.numel() for p in parameters), sum(p.numel() for p in parameters if p.requires_grad)))
    (total_1, trainable_1), (total_2, trainable_2) = counts
    described = dataclasses.replace(
        workload,
        params=float(total_1 + (depth - 1) * (total_2 - total_1)),
        trainable_params=float(trainable_1 + (depth - 1) * (trainable_2 - trainable_1)),
        embedding_params=float(shape.vocab_size * shape.d_model),  # the copy's input table is not tied to its output
        train_tokens=float(shallow.tokens_per_step * 3600),  # 3600 steps: GPU-hours then read as seconds per step
    )
    result = estimate(described, hardware, calibration=shallow)
    time_range, memory_range = dataclasses.astuple(result.gpu_hours), dataclasses.astuple(result.vram_gib)
    report["estimate"] = {
        "params": described.params,
        "trainable_params": described.trainable_params,
        "verdict": result.verdict,
        "seconds_per_step_low_expected_high": time_range,
        "seconds_per_step_measured": deep.seconds_per_step,
        # The measurement is itself a benchmark, with no data loading or checkpoints, so it
        # should match the estimator's best case, which is its low end before the noise margin.
        "seconds_error_of_best_case": _relative(time_range[0] * (1 + shallow.timing_error), deep.seconds_per_step),
        "seconds_within_range": time_range[0] <= deep.seconds_per_step <= time_range[2],
        "vram_gib_low_expected_high": memory_range,
        "breakdown_gib": dict(result.breakdown),
    }
    if deep.reserved_bytes is not None:
        # PyTorch cannot see the memory the GPU runtime itself uses, so the estimate's
        # allowance for it is taken off before comparing with what PyTorch reserved.
        runtime = (RUNTIME_GIB.low, RUNTIME_GIB.expected, RUNTIME_GIB.high)
        visible = [total - allowance for total, allowance in zip(memory_range, runtime)]
        measured = deep.reserved_bytes / GIB
        report["estimate"].update(
            vram_gib_without_runtime_allowance=visible,
            vram_gib_measured=measured,
            vram_error_of_expected=_relative(visible[1], measured),
            vram_within_range=visible[0] <= measured <= visible[2],
        )
    if shallow.has_memory and deep.peak_bytes is not None:
        working = shallow.fixed_bytes + depth * shallow.activation_bytes_per_layer
        peak = deep.static_bytes + working  # parameters, gradients and optimizer states are arithmetic
        reserved = peak + shallow.held_bytes
        report["memory_gib"] = {
            "measured_peak": deep.peak_bytes / GIB,
            "predicted_peak": peak / GIB,
            "peak_error": _relative(peak, deep.peak_bytes),
            "measured_reserved": deep.reserved_bytes / GIB,
            "predicted_reserved": reserved / GIB,
            "reserved_error": _relative(reserved, deep.reserved_bytes),
            "static": deep.static_bytes / GIB,
            "working_per_layer": shallow.activation_bytes_per_layer / GIB,
            "working_fixed": shallow.fixed_bytes / GIB,
            "held_by_allocator": shallow.held_bytes / GIB,
            "held_by_allocator_at_full_depth": (deep.reserved_bytes - deep.peak_bytes) / GIB,
            "fit_error": shallow.memory_error,
        }
    return report


# ----------------------------------------------------------------------------- reference backend

SUBJECTS = ["cat", "dog", "fox", "owl", "hen", "pig", "bat", "cow"]
COLOURS = ["red", "blue", "green", "black", "white", "grey", "brown", "pale"]
VERBS = ["sat on", "ran to", "slept by", "hid under"]
PLACES = ["the mat", "the rug", "the bed", "the gate"]


def check_reference(sizes: dict, device: str, work: Path) -> dict:
    """Train a small model from scratch, then LoRA on it, on ``device``; repeat and resume."""
    import tokenizers
    import torch

    from llmframework.backends.base import Batches
    from llmframework.backends.reference import ReferenceBackend
    from llmframework.dataloader import DeterministicLoader
    from llmframework.ingest import RecordStore, Source, convert
    from llmframework.manifest import sha256_file
    from llmframework.recipe import parse_recipe
    from llmframework.record import read_record
    from llmframework.run import run_recipe

    texts = [f"the {c} {s} {v} {p}" for c in COLOURS for s in SUBJECTS for v in VERBS for p in PLACES]
    held_out, training = texts[::9], [text for index, text in enumerate(texts) if index % 9]

    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(texts, tokenizers.trainers.BpeTrainer(vocab_size=200, special_tokens=["<unk>", "<s>", "</s>"]))
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)]
    )
    (work / "tokenizer").mkdir()
    tokenizer_file = work / "tokenizer" / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))

    def ingest(name, rows):
        raw = work / f"{name}.jsonl"
        raw.write_text("".join(json.dumps({"text": row}) + "\n" for row in rows), encoding="utf-8")
        return convert([Source(raw, license="Apache-2.0")], work / name).manifest, work / name

    manifest, root = ingest("train", training)
    eval_manifest, eval_root = ingest("eval", held_out)
    gate = [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.05}]
    batch = sizes["train_batch"]
    recipe = parse_recipe({
        "spec": 1,
        "name": "gpu-check",
        "init": {
            "mode": "scratch",
            "blueprint": {"family": "dense", "vocab_size": tokenizer.get_vocab_size(), "d_model": sizes["train_d_model"],
                          "n_layers": sizes["train_layers"], "n_heads": 4, "max_seq_len": 64},
            "tokenizer_sha256": sha256_file(tokenizer_file),
            "seed": 11,
            "schedule": {"warmup_steps": 4, "peak_lr": 3.0e-3, "decay": "cosine"},
        },
        "data": {"manifest": manifest.id, "licenses": ["Apache-2.0"]},
        "budget": {"max_gpu_hours": 1},
        "abort": {"loss_spike_factor": 3.0, "on_nan": "abort"},
        "stages": [
            {"name": "pretrain", "kind": "pretrain", "method": "full", "max_seq_len": 64, "exit_gate": gate,
             "params": {"batch_size": batch, "max_steps": 40, "checkpoint_every": 10}},
            {"name": "sft", "kind": "sft", "method": "lora", "max_seq_len": 64, "exit_gate": gate,
             "params": {"batch_size": batch, "max_steps": 20, "checkpoint_every": 10, "learning_rate": 2.0e-3}},
        ],
    })  # fmt: skip
    common = dict(manifest=manifest, data_root=root, eval_manifest=eval_manifest, eval_root=eval_root)
    cuda = torch.device(device).type == "cuda"

    def backend(kind=ReferenceBackend):
        return kind(tokenizer=tokenizer_file, device=device)

    def gate_of(stage):
        entry = next(e for e in read_record(stage.record) if e["kind"] == "gate")
        return {"start": entry["baseline"]["eval_loss"], "result": entry["candidate"]["eval_loss"]}

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    first = run_recipe(recipe, backend=backend(), out_dir=work / "first", **common)
    seconds = time.perf_counter() - began
    report = {
        "device": device,
        "seconds": seconds,
        "complete": first.complete,
        "stages": [
            {"stage": s.stage, "status": s.status, "steps": s.steps, "rollbacks": s.rollbacks, "tokens": s.train_tokens,
             "first_loss": s.losses[0][1] if s.losses else None, "last_loss": s.losses[-1][1] if s.losses else None,
             "eval_loss": gate_of(s) if s.decision is not None else None}
            for s in first.stages
        ],  # fmt: skip
        "peak_allocated_gib_during_run": torch.cuda.max_memory_allocated() / GIB if cuda else None,
    }

    loader = DeterministicLoader(manifest, seed=11, batch_size=batch, policy=recipe.license_policy)
    probe = backend().probe(recipe, recipe.stage("pretrain"), Batches(loader, RecordStore(manifest, root)), 5)
    report["probe"] = dataclasses.asdict(probe)

    def losses(result):
        return [loss for stage in result.stages for _, loss in stage.losses]

    def largest_gap(a, b):
        return max((abs(x - y) / max(abs(y), 1e-12) for x, y in zip(a, b)), default=None)

    second = run_recipe(recipe, backend=backend(), out_dir=work / "second", **common)
    report["repeat_run_largest_relative_loss_difference"] = largest_gap(losses(second), losses(first))

    class Crashing(ReferenceBackend):
        def train(self, recipe, stage, *args, **options):
            for event in super().train(recipe, stage, *args, **options):
                if stage["name"] == "sft" and event.kind == "loss" and event.step == 14:
                    raise KeyboardInterrupt
                yield event

    try:
        run_recipe(recipe, backend=backend(Crashing), out_dir=work / "resumed", **common)
    except KeyboardInterrupt:
        pass
    resumed = run_recipe(recipe, backend=backend(), out_dir=work / "resumed", resume=True, **common)
    tail = [loss for step, loss in first.stages[-1].losses if step >= resumed.stages[-1].losses[0][0]]
    report["resume"] = {
        "complete": resumed.complete,
        "resumed_at_step": resumed.stages[-1].losses[0][0],
        "largest_relative_loss_difference": largest_gap([loss for _, loss in resumed.stages[-1].losses], tail),
        "final_eval_loss": [gate_of(resumed.stages[-1])["result"], gate_of(first.stages[-1])["result"]],
    }
    return report


# ----------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda", help="cuda (default), cuda:1, or cpu for a dry run")
    parser.add_argument("--quick", action="store_true", help="smaller sizes")
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--depth", type=int, help="the full depth that the extrapolation is checked against")
    parser.add_argument("--out", default="gpu-check-report.json")
    args = parser.parse_args()

    try:
        import torch
    except ModuleNotFoundError:
        print("PyTorch is not installed in this Python.")
        print('Install a CUDA build first (https://pytorch.org/get-started/locally/), then:')
        print('    python -m pip install -e ".[dev,reference]"')
        return 2
    except (ImportError, OSError) as error:  # installed, but its compiled library would not load
        print(f"PyTorch is installed but could not be loaded: {type(error).__name__}: {error}\n")
        if "application control" in str(error).lower():
            print("Windows blocked PyTorch's library. This is Smart App Control or an organisation's policy,")
            print("and it applies to administrators too. Run the check in a Linux container or WSL2 instead:")
            print('see "Checking a GPU" in the README.')
        else:
            print("A broken or mismatched install is the usual cause. Try a fresh virtual environment in a")
            print('short path (see "Checking a GPU" in the README).')
        return 2
    try:
        from llmframework.devices import device_problem
    except ImportError:
        print('llmframework is not installed in this Python: python -m pip install -e ".[dev,reference]"')
        return 2
    on_cpu = args.device == "cpu"
    problem = None if on_cpu else device_problem(torch, args.device)
    if problem is not None:
        print(f"The GPU cannot be used as things are:\n\n  {problem}\n")
        print("Or pass --device cpu for a dry run without a GPU (no memory figures).")
        return 2

    small = args.quick or on_cpu
    sizes = {
        "d_model": args.d_model or (128 if on_cpu else 512 if small else 1024),
        "seq_len": args.seq_len or (64 if on_cpu else 256 if small else 512),
        "batch_size": args.batch_size or 4,
        "depth": args.depth or (8 if on_cpu else 16 if small else 24),
        "steps": 6 if small else 12,
        "time_limit": 60.0,
        "train_d_model": 64 if on_cpu else 256,
        "train_layers": 2 if on_cpu else 4,
        "train_batch": 16,
    }
    from llmframework import __version__, benchmark

    hardware = benchmark.detect_hardware(args.device)
    report = {
        "llmframework": __version__,
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "software": benchmark.software(),
        "device": {"name": hardware.name, "memory_gib": hardware.vram_gib, "count": hardware.count},
        "sizes": sizes,
        "calibration": [],
    }
    cases = [
        {"name": "full", "method": "full"},
        {"name": "lora", "method": "lora"},
        {"name": "lora + gradient checkpointing", "method": "lora", "grad_checkpointing": True},
    ]
    for case in cases:
        print(f"calibration: {case['name']} ...", flush=True)
        try:
            report["calibration"].append(check_calibration(case, sizes, args.device))
        except Exception as error:  # noqa: BLE001 - every failure belongs in the report
            report["calibration"].append({"case": case["name"], "error": f"{type(error).__name__}: {error}",
                                          "codes": list(getattr(error, "codes", ()))})  # fmt: skip
    print("reference backend ...", flush=True)
    try:
        with tempfile.TemporaryDirectory() as work:
            report["reference_backend"] = check_reference(sizes, args.device, Path(work))
    except Exception as error:  # noqa: BLE001
        lines = traceback.format_exception_only(type(error), error)
        frames = [f"{Path(f.filename).name}:{f.lineno} in {f.name}" for f in traceback.extract_tb(error.__traceback__)[-4:]]
        report["reference_backend"] = {"error": "".join(lines).strip(), "where": frames}

    text = json.dumps(_round(report), indent=2)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    print(f"\nSaved to {args.out}. Share the JSON above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
