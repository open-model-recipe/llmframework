"""Check the LLaMA-Factory backend on this machine, and print a report to share.

    python scripts/llamafactory_check.py

LLaMA-Factory is installed with this project; ``--command`` names the ``llamafactory-cli``
of another environment, to check that one instead. The check:

1. builds a small model with random weights and a tokenizer, using the engine's own Python;
2. trains it through the backend with LoRA, with full training, with LoRA in bf16 and with
   QLoRA, each judged by the core, evaluated and exported; and likewise a DPO stage, a KTO
   stage and a reward model, on preferences and feedback;
3. resumes a run from the engine's checkpoint and compares it with the unbroken run;
4. restarts from a checkpoint as a rollback would, at half the learning rate;
5. stops a run part-way and checks that the engine really stopped.

A case that fails is reported with the engine's error and the check goes on: QLoRA, for
one, needs a GPU and bitsandbytes. Nothing is downloaded and nothing is kept. With
``--checkpoint DIR`` a real local model is used in place of the small one.

The report holds library and device names, losses and timings. Error text has the working
directory and the home directory replaced; read it before sharing all the same.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ANIMALS = ["cat", "dog", "fox", "owl", "hen", "pig", "bat", "cow"]
PLACES = ["mat", "rug", "bed", "gate", "barn", "roof", "pond", "hill"]
CHATS = [[{"role": "user", "content": f"where does the {animal} sleep on day {day} ?"},
          {"role": "assistant", "content": f"the {animal} sleeps on the {place} on day {day}"}]
         for animal, place in zip(ANIMALS, PLACES) for day in range(16)]  # fmt: skip
# A preference: the question, the real answer and a scrambled one. Feedback: the question
# with one of the two, marked as wanted or not.
PAIRS = [{"messages": chat[:1], "chosen": chat[1]["content"],
          "rejected": " ".join(reversed(chat[1]["content"].split()))} for chat in CHATS]  # fmt: skip
FEEDBACK = [{"messages": [pair["messages"][0], {"role": "assistant", "content": pair["chosen" if index % 2 else "rejected"]}],
             "label": bool(index % 2)} for index, pair in enumerate(PAIRS)]  # fmt: skip
RECORDS = {"sft": [{"messages": chat} for chat in CHATS], "dpo": PAIRS, "reward_model": PAIRS, "kto": FEEDBACK}
TEMPLATE = ("{% for m in messages %}{{ m['role'] + ' : ' + m['content'] + ' </s> ' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ 'assistant : ' }}{% endif %}")  # fmt: skip
GATE = [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.0}]
STEPS, EVERY, BATCH = 12, 4, 8


# ----------------------------------------------------------------------------- run by the engine's Python

def build_model(directory: Path, d_model: int, layers: int) -> None:
    """A small Llama-style model with random weights and a tokenizer with a chat template."""
    import tokenizers
    import torch
    import transformers

    torch.manual_seed(0)
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    words = [message["content"] for chat in CHATS for message in chat] + ["user : assistant :"]
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<s>", "</s>", "<pad>"])
    tokenizer.train_from_iterator(words, trainer)
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>",
                                                eos_token="</s>", pad_token="<pad>", chat_template=TEMPLATE)  # fmt: skip
    directory.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(directory))
    config = transformers.LlamaConfig(
        vocab_size=len(fast), hidden_size=d_model, intermediate_size=4 * d_model, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=3,
    )  # fmt: skip
    transformers.LlamaForCausalLM(config).save_pretrained(str(directory))
    (directory / "README.md").write_text("---\nlicense: apache-2.0\n---\n", encoding="utf-8")


def outer_product() -> None:
    """One batched outer product on the GPU: an operation PyTorch may hand to a kernel it
    compiles on first use, which needs a C compiler."""
    import torch

    left, right = torch.ones(2, 3, 1, device="cuda"), torch.ones(2, 1, 4, device="cuda")
    print(json.dumps({"sum": float(torch.bmm(left, right).sum())}))


def describe_device() -> dict:
    import torch

    found = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if found["cuda_available"]:
        found["name"] = torch.cuda.get_device_name(0)
        found["memory_gib"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
        found["bf16_supported"] = torch.cuda.is_bf16_supported()
    return found


# ----------------------------------------------------------------------------- the check

def _round(value, digits=4):
    if isinstance(value, float):
        return value if not math.isfinite(value) or value == 0 else float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {key: _round(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(item, digits) for item in value]
    return value


def _largest_difference(ours: dict, theirs: dict):
    shared = sorted(ours.keys() & theirs.keys())
    return max((abs(ours[step] - theirs[step]) / abs(theirs[step]) for step in shared), default=None)


class Check:
    def __init__(self, args, work: Path):
        from llmframework.backends.llamafactory import LlamaFactoryBackend
        from llmframework.ingest import Source, convert

        self.work, self.args = work, args
        if args.checkpoint:
            self.model = Path(args.checkpoint)
        else:
            self.model = work / "model"
            self._engine_python("--build-model", str(self.model), "--d-model", str(args.d_model), "--layers", str(args.layers))
        self.backend = LlamaFactoryBackend(checkpoints={"local/model": self.model}, gpu=args.gpu,
                                           command=[args.command] if args.command else None)  # fmt: skip
        self.info = self.backend.describe_checkpoint("local/model", "")

        def ingest(name, rows):
            raw = work / f"{name}.jsonl"
            raw.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return convert([Source(raw, license="Apache-2.0")], work / name).manifest, work / name

        # For each stage kind: its training data and its held-out data (one day in eight).
        self.data = {}
        for kind, rows in RECORDS.items():
            if kind == "reward_model":
                self.data[kind] = self.data["dpo"]
                continue
            held_out = rows[::8]
            self.data[kind] = (*ingest(f"{kind}-train", [row for row in rows if row not in held_out]),
                               *ingest(f"{kind}-held-out", held_out))  # fmt: skip

    def _engine_python(self, *arguments: str, environment: dict | None = None) -> str:
        done = subprocess.run([self.args.engine_python, str(Path(__file__).resolve()), *arguments],
                              capture_output=True, text=True, check=False,
                              env={**os.environ, **(environment or {})})  # fmt: skip
        if done.returncode:
            raise RuntimeError(f"the engine's Python ({self.args.engine_python}) failed:\n{done.stderr.strip()[-1500:]}")
        return done.stdout

    def device(self) -> dict:
        found = json.loads(self._engine_python("--describe-device").strip().splitlines()[-1])
        found["c_compiler"] = next((name for name in ("cc", "gcc", "clang") if shutil.which(name)), None)
        if found.get("cuda_available"):
            found["kernels_compiled_at_run_time"] = self.run_time_kernels()
        return found

    def run_time_kernels(self) -> dict:
        """Whether this PyTorch needs a C compiler to run a model on the GPU, and whether
        the switch the backend sets (TORCH_DISABLE_NATIVE_JIT) removes the need. Each try
        is a fresh process that is given no compiler and an empty kernel cache."""
        report = {}
        for name, switch in (("left_on", {}), ("switched_off_as_the_backend_does", {"TORCH_DISABLE_NATIVE_JIT": "1"})):
            none = {"CC": str(self.work / "no-compiler"), "TRITON_CACHE_DIR": str(self.work / f"kernels-{name}")}
            try:
                self._engine_python("--outer-product", environment={**none, **switch})
                report[name] = "works without a C compiler"
            except RuntimeError as error:
                report[name] = f"needs a C compiler: {str(error).strip().splitlines()[-1][:200]}"
        return report

    def recipe(self, method: str, kind: str = "sft", **params):
        from llmframework.recipe import parse_recipe

        template = {"template": self.args.template} if self.args.template else {}
        train = self.data[kind][0]
        return parse_recipe({
            "spec": 1,
            "name": "llamafactory-check",
            "init": {"mode": "base", "checkpoint": "local/model", "revision": self.info.revision,
                     "tokenizer_sha256": self.info.tokenizer_sha256, "seed": 3},
            "data": {"manifest": train.id, "licenses": ["Apache-2.0"]},
            "budget": {"max_gpu_hours": 1},
            "abort": {"loss_spike_factor": 3.0, "on_nan": "abort"},
            "stages": [{"name": "sft", "kind": kind, "method": method, "max_seq_len": 64, "exit_gate": GATE,
                        "params": {"batch_size": BATCH, "max_steps": STEPS, "checkpoint_every": EVERY,
                                   "learning_rate": 1.0e-3 if method == "full" else 1.0e-2, "precision": "fp32",
                                   **template, **params}}],
        })  # fmt: skip

    def stage(self, name: str, method: str, kind: str = "sft", **params) -> dict:
        """One stage through the whole run loop: train, evaluate, gate, export."""
        from llmframework.record import read_record
        from llmframework.run import run_stage

        began = time.monotonic()
        train, train_root, held, held_root = self.data[kind]
        result = run_stage(self.recipe(method, kind, **params), "sft", backend=self.backend, manifest=train,
                           data_root=train_root, out_dir=self.work / "runs" / name, eval_manifest=held,
                           eval_root=held_root)  # fmt: skip
        gate = next((entry for entry in read_record(result.record) if entry["kind"] == "gate"), {})
        accuracy = {"eval_accuracy": {"start": (gate.get("baseline") or {}).get("eval_accuracy"),
                                      "result": (gate.get("candidate") or {}).get("eval_accuracy")}}  # fmt: skip
        return {
            "status": result.status,
            "steps": result.steps,
            "rollbacks": result.rollbacks,
            "train_tokens": result.train_tokens,
            "seconds": time.monotonic() - began,
            "first_loss": result.losses[0][1] if result.losses else None,
            "last_loss": result.losses[-1][1] if result.losses else None,
            "eval_loss": {"start": (gate.get("baseline") or {}).get("eval_loss"),
                          "result": (gate.get("candidate") or {}).get("eval_loss")},
            **(accuracy if accuracy["eval_accuracy"]["result"] is not None else {}),
            "exported": sorted(path.name for path in result.exported.iterdir()) if result.exported else None,
        }  # fmt: skip

    def _train(self, state, out: Path, total: int = STEPS, every: int = EVERY):
        from llmframework.backends.base import Batches
        from llmframework.dataloader import DeterministicLoader
        from llmframework.ingest import RecordStore

        recipe = self.recipe("lora")
        train, train_root = self.data["sft"][:2]
        loader = DeterministicLoader(train, seed=3, batch_size=BATCH, policy=recipe.license_policy)
        data = Batches(loader, RecordStore(train, train_root))
        return self.backend.train(recipe, recipe.stage("sft"), data, state, out_dir=out, total_steps=total,
                                  checkpoint_every=every)  # fmt: skip

    def resume_and_rollback(self) -> dict:
        """From the LoRA run's first checkpoint: the engine's exact resume, and a rollback restart."""
        from llmframework.backends.base import TrainState

        segment = self.work / "runs" / "lora" / "checkpoints" / "segment-00000000-lr1"
        unbroken = {}
        for line in (segment / "trainer_log.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if "loss" in entry:
                unbroken[entry["current_steps"] - 1] = entry["loss"]
        checkpoint = str(segment / f"checkpoint-{EVERY}")
        report = {}
        for name, scale in (("resume", 1.0), ("rollback", 0.5)):
            events = list(self._train(TrainState(EVERY, checkpoint, scale), self.work / "runs" / "lora" / "checkpoints"))
            losses = {event.step: event.data["loss"] for event in events if event.kind == "loss"}
            rates = {event.step: event.data["learning_rate"] for event in events if event.kind == "loss"}
            report[name] = {
                "steps": sorted(losses),
                "first_step_loss_difference": _largest_difference({EVERY: losses[EVERY]}, unbroken),
                "largest_relative_loss_difference": _largest_difference(losses, unbroken),
                "first_learning_rate": rates[EVERY],
                "finished": events[-1].kind == "done",
            }
        return report

    def stop(self) -> dict:
        """Stop a long run after five steps: the engine must stop, and keep only what was reported."""
        from llmframework.backends.base import TrainState

        out = self.work / "runs" / "stopped"
        events, reported = self._train(TrainState(), out, total=5000, every=2), []
        for event in events:
            reported.append([event.kind, event.step])
            if event.kind == "loss" and event.step == 4:
                break
        time.sleep(1.0)  # let the engine run ahead of what was reported
        events.close()
        log = out / "segment-00000000-lr1" / "trainer_log.jsonl"
        ran = len(log.read_text(encoding="utf-8").splitlines())
        time.sleep(3.0)
        return {
            "reported": reported,
            "steps_the_engine_had_run": ran,
            "engine_stopped": len(log.read_text(encoding="utf-8").splitlines()) == ran,
            "checkpoints_left": sorted(path.name for path in log.parent.glob("checkpoint-*")),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--command", help="the llamafactory-cli of another environment (default: the one installed here)")
    parser.add_argument("--engine-python", help="the Python that LLaMA-Factory is installed in, when it is not beside --command")
    parser.add_argument("--checkpoint", help="a local model directory to use in place of the small random model")
    parser.add_argument("--template", help="LLaMA-Factory's template name for --checkpoint, if its tokenizer has none")
    parser.add_argument("--gpu", default="0", help="the device the engine may use (CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--out", default="llamafactory-check-report.json")
    parser.add_argument("--only", help="run only these cases, e.g. dpo,kto (resume_and_rollback needs lora)")
    parser.add_argument("--build-model", help=argparse.SUPPRESS)
    parser.add_argument("--describe-device", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--outer-product", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.outer_product:
        outer_product()
        return 0
    if args.build_model:
        build_model(Path(args.build_model), args.d_model, args.layers)
        return 0
    if args.describe_device:
        print(json.dumps(describe_device()))
        return 0

    try:
        import tokenizers  # noqa: F401

        import llmframework
    except ImportError as error:
        print(f'{error}\nInstall this project first: python -m pip install -e ".[dev]"')
        return 2
    if args.command:
        found = shutil.which(args.command)
        if found is None:
            print(f"{args.command} was not found. Pass the full path of a llamafactory-cli, or leave --command out")
            print("to use the LLaMA-Factory installed with this project.")
            return 2
        args.command = found
        if not args.engine_python:
            beside = [Path(found).parent / name for name in ("python", "python.exe", "python3")]
            args.engine_python = str(next((path for path in beside if path.is_file()), sys.executable))
    else:
        if importlib.util.find_spec("llamafactory") is None:
            print('LLaMA-Factory is not installed in this environment. It comes with this project:')
            print('python -m pip install -e ".[dev]"')
            return 2
        args.engine_python = args.engine_python or sys.executable

    work = Path(tempfile.mkdtemp(prefix="llamafactory-check-"))
    report = {"llmframework": llmframework.__version__, "python": platform.python_version(),
              "system": f"{platform.system()} {platform.machine()}"}  # fmt: skip

    def tidy(text: str) -> str:
        return text.replace(str(work), "<work>").replace(str(Path.home()), "~")[-4000:]

    try:
        try:
            check = Check(args, work)
            report["engine"] = dict(check.backend.versions())
            report["device"] = check.device()
        except Exception as error:  # noqa: BLE001 - the report is the point
            print(f"The check could not start: {type(error).__name__}: {tidy(str(error))}")
            return 2
        if not report["device"].get("cuda_available"):
            print("Note: the engine's PyTorch cannot see a CUDA GPU, so this runs on the CPU.\n")
        report["model"] = "given checkpoint" if args.checkpoint else {"d_model": args.d_model, "layers": args.layers}
        cases = [
            ("lora", lambda: check.stage("lora", "lora")),
            ("resume_and_rollback", check.resume_and_rollback),
            ("stop", check.stop),
            ("full", lambda: check.stage("full", "full")),
            ("lora_bf16", lambda: check.stage("lora-bf16", "lora", precision="bf16")),
            ("qlora", lambda: check.stage("qlora", "qlora")),
            ("dpo", lambda: check.stage("dpo", "lora", "dpo")),
            ("dpo_full", lambda: check.stage("dpo-full", "full", "dpo", learning_rate=1.0e-4)),
            ("kto", lambda: check.stage("kto", "lora", "kto")),
            ("reward_model", lambda: check.stage("reward-model", "lora", "reward_model")),
            ("reward_model_full", lambda: check.stage("reward-model-full", "full", "reward_model")),
        ]
        wanted = set(args.only.split(",")) if args.only else None
        unknown = sorted((wanted or set()) - {name for name, _ in cases})
        if unknown:
            print(f"Unknown case: {', '.join(unknown)}. The cases are {', '.join(name for name, _ in cases)}.")
            return 2
        cases = [(name, run) for name, run in cases if wanted is None or name in wanted]
        for name, run in cases:
            print(f"{name} ...", flush=True)
            try:
                report[name] = run()
            except Exception as error:  # noqa: BLE001 - one failed case must not hide the others
                report[name] = {"error": f"{type(error).__name__}: {tidy(str(error))}",
                                "codes": list(getattr(error, "codes", ()))}  # fmt: skip
    finally:
        shutil.rmtree(work, ignore_errors=True)

    text = json.dumps(_round(report), indent=2)
    print("\n" + text)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    failed = [name for name, _ in cases if "error" in report.get(name, {})]
    print(f"\nSaved to {args.out}. " + (f"Failed: {', '.join(failed)}. " if failed else "Every case ran. ")
          + "Share the JSON above.")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
