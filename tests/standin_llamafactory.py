"""A stand-in for ``llamafactory-cli`` with no machine learning in it.

It is started the same way (``<action> <config file>``), reads the same configuration
keys and writes the same files as LLaMA-Factory does, so the backend's handling of the
engine as a separate program is tested for real: configuration, data files, the loss log,
checkpoints, resume, evaluation, export, being stopped, and failing.

A model's "weights" are one number, the amount of training it has had: ``weights.json``
in a model directory, ``adapter_weights.json`` in an adapter. Loss falls with it.

Like LLaMA-Factory, a ``dpo`` or ``kto`` stage is measured against a reference model:
``ref_model`` when given, else the model without its adapter when training with one, else
the model itself, which in an evaluation makes every model score the same. A ``rm`` stage
writes a value head beside what it saves.

Environment (all optional):
    STANDIN_TRACE   a directory: every launch's action, configuration and environment
                    is appended to ``launches.jsonl`` there
    STANDIN_SPIKE   "<step>@<learning rate>": that trainer step reports a huge loss when
                    the run has that learning rate
    STANDIN_CRASH   "<step>": exit with an error after that trainer step, once
    STANDIN_DELAY   seconds per step (default 0.01)
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, document):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(document), encoding="utf-8")


def trained(config):
    """How much training the model the configuration names has had."""
    amount = read(Path(config["model_name_or_path"]) / "weights.json")["steps"]
    if config.get("adapter_name_or_path"):
        amount += read(Path(config["adapter_name_or_path"]) / "adapter_weights.json")["steps"]
    return amount


def save(config, directory, amount):
    """Write a model (full training) or an adapter (LoRA) that has had ``amount`` of training."""
    directory = Path(directory)
    base = Path(config["model_name_or_path"])
    if config["finetuning_type"] == "full":
        write(directory / "weights.json", {"steps": amount})
        shutil.copyfile(base / "config.json", directory / "config.json")
    else:
        write(directory / "adapter_weights.json", {"steps": amount - read(base / "weights.json")["steps"]})
        write(directory / "adapter_config.json", {"r": config["lora_rank"], "target_modules": config["lora_target"]})
    if config["stage"] == "rm":
        write(directory / "value_head.safetensors", {"steps": amount})


def rows(config, name):
    """The records of a dataset. One that does not fit the stage is an error here; the
    real engine drops it and carries on, which is why the backend must not send one."""
    info = read(Path(config["dataset_dir"]) / "dataset_info.json")[name]
    lines = (Path(config["dataset_dir"]) / info["file_name"]).read_text(encoding="utf-8").splitlines()
    found, stage, columns = [json.loads(line) for line in lines], config["stage"], info.get("columns", {})
    for row in found:
        if stage == "pt":
            good = isinstance(row.get(columns.get("prompt")), str)
        elif stage in ("rm", "dpo"):
            good = (info.get("ranking") is True and len(row["messages"]) % 2 == 1
                    and all(row[columns[key]]["role"] == "assistant" for key in ("chosen", "rejected")))
        elif stage == "kto":
            good = len(row["messages"]) % 2 == 0 and isinstance(row[columns["kto_tag"]], bool)
        else:
            good = not info.get("ranking") and "kto_tag" not in columns and len(row["messages"]) % 2 == 0
        if not good:
            raise SystemExit(f"stand-in: a record of {name} does not fit a {stage} stage: {row}")
    return found


def reference(config):
    """How much training the model a dpo or kto stage is measured against has had."""
    if config.get("ref_model"):
        return read(Path(config["ref_model"]) / "weights.json")["steps"]
    if config.get("do_train") and config["finetuning_type"] != "full":
        return read(Path(config["model_name_or_path"]) / "weights.json")["steps"]
    return trained(config)


def loss_after(amount):
    return round(4.0 / (1.0 + 0.1 * amount), 4)


def train(config):
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = out / "trainer_log.jsonl"
    if config.get("overwrite_output_dir") and log.exists():
        log.unlink()
    data, batch, total = rows(config, config["dataset"]), config["per_device_train_batch_size"], config["max_steps"]
    start, before = 0, trained(config)
    if config.get("resume_from_checkpoint"):
        start = read(Path(config["resume_from_checkpoint"]) / "trainer_state.json")["global_step"]
    spike = os.environ.get("STANDIN_SPIKE", "@").split("@")
    crash, marker = os.environ.get("STANDIN_CRASH"), Path(os.environ.get("STANDIN_TRACE", out)) / "crashed"
    for step in range(start + 1, total + 1):
        records = data[(step - 1) * batch : step * batch]
        with open(out / "seen.jsonl", "a", encoding="utf-8") as seen:
            seen.write(json.dumps({"step": step, "records": records}) + "\n")
        loss = loss_after(before + step - 1)
        if spike[0] == str(step) and float(spike[1]) == config["learning_rate"]:
            loss = 500.0
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps({"current_steps": step, "total_steps": total, "loss": loss,
                                   "lr": config["learning_rate"]}) + "\n")
        if step % config["save_steps"] == 0 or step == total:
            checkpoint = out / f"checkpoint-{step}"
            save(config, checkpoint, before + step)
            write(checkpoint / "trainer_state.json", {"global_step": step})
            write(checkpoint / "optimizer.pt", {"lr": config["learning_rate"]})
        if crash == str(step) and not marker.exists():
            marker.write_text("crashed once", encoding="utf-8")
            print("stand-in: simulated crash")
            return 3
        time.sleep(float(os.environ.get("STANDIN_DELAY", "0.01")))
    save(config, out, before + total)
    write(out / "train_results.json", {"train_loss": 0.0})
    with open(log, "a", encoding="utf-8") as file:  # the end-of-training summary carries no loss
        file.write(json.dumps({"current_steps": total, "total_steps": total}) + "\n")
    return 0


def evaluate(config):
    count, amount = len(rows(config, config["eval_dataset"])), trained(config)
    results = {"eval_loss": loss_after(amount), "eval_samples": count}
    if config["stage"] in ("dpo", "kto"):
        ahead = amount - reference(config)
        results["eval_loss"] = round(0.6931 / (1.0 + 0.1 * ahead), 4)
        if config.get("ref_model") and config["stage"] == "dpo":
            results["eval_rewards/accuracies"] = 1.0 if ahead > 0 else 0.0
    elif config["stage"] == "rm":
        results["eval_accuracy"] = min(1.0, 0.5 + 0.05 * amount)
    write(Path(config["output_dir"]) / "eval_results.json", results)
    return 0


def export(config):
    out, base = Path(config["export_dir"]), Path(config["model_name_or_path"])
    out.mkdir(parents=True, exist_ok=True)
    write(out / "weights.json", {"steps": trained(config), "merged": True})
    for name in ("config.json", "tokenizer.json"):
        shutil.copyfile(base / name, out / name)
    return 0


def main():
    action = sys.argv[1]
    if action == "env":
        print("- `llamafactory` version: 0.0.0+standin\n- Python version: " + sys.version.split()[0])
        return 0
    config = read(sys.argv[2])
    trace = os.environ.get("STANDIN_TRACE")
    if trace:
        Path(trace).mkdir(parents=True, exist_ok=True)
        kept = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "CUDA_VISIBLE_DEVICES", "USE_HUB_KERNELS")}
        with open(Path(trace) / "launches.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps({"action": action, "config": config, "environment": kept}) + "\n")
    if action == "export":
        return export(config)
    if action == "train":
        return train(config) if config.get("do_train") else evaluate(config)
    print(f"stand-in: unknown action {action}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
