<p align="center">
  <img src="assets/logo.svg" width="128" height="128" alt="LLM Framework logo: a graphics card with two fans">
</p>

# LLM Framework

A model-agnostic, provenance-first tool for producing language models: adapt an existing
checkpoint (`base`, the default, e.g. Olmo 3) or initialise a new one (`scratch`), with
pinned data, cost estimates up front, deterministic training order and promotion gates.

**Status: the pipeline runs end to end on two training backends.** It is meant for models
of any size, adapted from a checkpoint or trained from scratch. Tested on a CPU and on a
CUDA GPU: converting raw files into pinned shards, validating a recipe, estimating VRAM
and GPU-hours (checked against measurements on the GPU), deterministic data order with
exact resume, stability guardrails with rollback, a tamper-evident run record, and
promotion gates. The reference backend (`transformers` + PEFT) trains a model from scratch
or with LoRA on a checkpoint, and has run on a CUDA GPU. The LLaMA-Factory backend trains
with full training, LoRA or QLoRA; it has run against the real engine on a CPU and not yet
on a GPU. Every run so far has used a small model on one device. MoE, data per stage,
multi-GPU training and a command line are still to do.

| Read | For |
|---|---|
| [docs/SPEC.md](docs/SPEC.md) | the specification, with numbered invariants |
| [docs/REVIEW.md](docs/REVIEW.md) | ambiguities, missing invariants and failure modes found in the first draft |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the minimal vertical slice, file layout and backend adapter contract |
| [tests/](tests/) | one contract test per invariant |

## Raw data formats

| Format | Suffixes | Becomes | Needs |
|---|---|---|---|
| Plain text, Markdown | `.txt` `.text` `.md` `.markdown` | one record per file | |
| HTML | `.html` `.htm` | one record: visible text, no scripts, styles or navigation | |
| XML | `.xml` | one record per file, or per element named in a mapping | |
| Word | `.docx` | one record: body paragraphs and table cells | |
| PDF | `.pdf` | one record; scanned PDFs are rejected as `needs_ocr` | `pypdf` |
| JSON, JSON Lines | `.json` `.jsonl` `.ndjson` | one record per object | a `text` or `messages` field, a mapping, or a named layout |
| CSV, TSV | `.csv` `.tsv` | one record per row | a `text` column, a mapping, or the Alpaca layout |
| Excel | `.xlsx` `.xlsm` `.xls` | one record per row, sheet by sheet | `openpyxl` / `xlrd`, and a `text` column or a mapping |

Licences are SPDX identifiers (`Apache-2.0`, `CC-BY-4.0`, ...) or `LicenseRef-<name>`; a
source with no licence is kept but quarantined, and a misspelt one is an error.

Legacy binary Word files (`.doc`) are not read: they are rejected as `needs_conversion`, so
save them as `.docx` first. Anything a file cannot give is reported with a reason; nothing
is dropped silently.

A record holds one of four kinds of content, and each kind of training stage takes one:

| Kind | Fields | Trains |
|---|---|---|
| text | `text` | `pretrain` |
| conversation | `messages` of `{role, content}` | `sft` |
| preference | `messages` ending with the user's turn, plus `chosen` and `rejected` replies | `dpo`, `reward_model` |
| feedback | `messages` ending with the assistant's turn, plus `label` (true: wanted) | `kto` |

JSON and JSON Lines written for other tools are read by naming the layout:
`format="alpaca"` (`instruction`, `input`, `output`, `system`, `history`), `"sharegpt"`
(`conversations` of `{from, value}`) or `"openai"` (`messages`). Each may carry `chosen`
and `rejected`, or `label`, and a mapping renames a layout's fields. A layout is never
guessed, and a record that states half a preference is rejected, not read as a
conversation.

```python
from pathlib import Path
from llmframework.ingest import Source, convert

report = convert(
    [
        Source(Path("raw/handbook.pdf"), license="CC-BY-4.0"),
        Source(Path("raw/tickets.csv"), license="Apache-2.0", mapping={"text": "description"}),
        Source(Path("raw/chats.json"), license="MIT", format="sharegpt"),
        Source(Path("raw/wiki"), license="CC-BY-SA-4.0"),  # a folder: every file under it
    ],
    Path("data"),
)
print(report.manifest.id, report.records, report.rejections)
```

## Estimating VRAM and GPU-hours

```python
from llmframework import benchmark
from llmframework.estimate import Workload, estimate

workload = Workload(params=7.3e9, train_tokens=5e7, seq_len=2048, batch_size=1,
                    d_model=4096, n_layers=32, method="qlora")
hardware = benchmark.detect_hardware()
calibration = benchmark.run(workload, hardware)        # about a minute; needs PyTorch
result = estimate(workload, hardware, calibration=calibration)
print(result.verdict, result.vram_gib, result.gpu_hours, *result.assumptions, sep="\n")
```

The benchmark trains a shallow copy of the model (same width, context, batch size and
method, random weights) at a few depths and extrapolates to the full depth, so it needs no
download and works even when the full model would not fit. Without it, `estimate(workload,
hardware)` gives an analytic estimate from a device's rated FLOP/s. Every estimate is a
range and lists what it assumed.

## Training

```python
from pathlib import Path
from llmframework.backends.reference import ReferenceBackend
from llmframework.manifest import load_manifest
from llmframework.recipe import parse_recipe
from llmframework.run import run_recipe

recipe = parse_recipe(recipe_document)                 # a mapping, e.g. loaded from YAML
result = run_recipe(
    recipe,
    backend=ReferenceBackend(checkpoints={"my-org/base-model": Path("checkpoints/base")}),
    manifest=load_manifest(Path("data/manifest.json")), data_root=Path("data"),
    eval_manifest=load_manifest(Path("eval/manifest.json")), eval_root=Path("eval"),
    out_dir=Path("runs/specialist-1"),
)
print(result.status, result.complete, result.checkpoint)
for stage in result.stages:
    print(stage.stage, stage.status, stage.rollbacks, stage.gpu_hours)
```

Before any compute is spent, the run checks the recipe against the tokenizer, the
checkpoint, the data and what the backend can do. During training the core, not the
backend, judges every step: a loss spike rolls the run back to the last good checkpoint at
half the learning rate, and a spent budget stops it. Afterwards the result is evaluated
against its starting point on the held-out set and is `promoted` only if it passes the
stage's exit gate. A promoted stage exports a self-contained checkpoint, the next stage
starts from it, and the recipe stops at the first stage that is not promoted. Each stage's
`record.jsonl` records all of it; pass `resume=True` to continue a run that was
interrupted.

### Training with LLaMA-Factory

The reference backend is simple and runs on one device. The same recipe can also run on
[LLaMA-Factory](https://github.com/hiyouga/LlamaFactory), which adds QLoRA and the rest of
its training methods. LLaMA-Factory is installed with this project, along with what it
needs (PyTorch, `transformers`, PEFT) and `bitsandbytes` for QLoRA, so there is nothing
else to set up:

```python
from llmframework.backends.llamafactory import LlamaFactoryBackend

backend = LlamaFactoryBackend(
    checkpoints={"my-org/base-model": Path("checkpoints/base")},   # local directories only
)
result = run_recipe(recipe, backend=backend, ...)                    # everything else as above
```

The backend starts LLaMA-Factory as a separate program and never imports it. To use a
LLaMA-Factory installed somewhere else, pass `command=["/path/to/llamafactory-cli"]`.

A stage's `kind` may be `pretrain`, `sft`, `dpo`, `kto` or `reward_model`, its `method`
`full`, `lora` or `qlora`, and `params.extra` passes any other LLaMA-Factory setting
through, for example `{"use_dora": true}`. A `dpo` stage (`params.pref_loss` picks the
variant: `sigmoid`, `ipo`, `orpo`, `simpo`, ...) and a `kto` stage are measured against the
model they started from; a `reward_model` stage ends its recipe, and its export is a model
with a value head. PPO is not available: LLaMA-Factory 0.9.5 cannot run it with the
libraries it installs. The core stays in charge:
the engine is handed the data in the recipe's order and told not to shuffle, every step's
loss is judged as it is logged, a loss spike stops the engine and restarts it from the last
good checkpoint, and promotion is still decided by the stage's exit gate. The engine runs
offline on one GPU. Different stages of one recipe can use different backends.

To check the backend on your own machine:

```
python -m pip install -e ".[dev]"
python scripts/llamafactory_check.py
```

It builds a small model, trains it through the backend with LoRA, full training, LoRA in
bf16 and QLoRA, resumes a run from the engine's checkpoint, restarts one as a rollback
would, stops one part-way, and trains DPO, KTO and reward-model stages. A case that fails
is reported and the check goes on (`--only dpo,kto` runs some of them); it downloads
nothing and prints a JSON report. In a container, for a GPU:

```
docker run --rm --gpus all -v llm-pip-cache:/root/.cache/pip -v <path to this repository>:/src:ro python:3.12-slim bash -c "cp -r /src /work && cd /work && pip install -q -e '.[dev]' && python scripts/llamafactory_check.py"
```

For an older card, add the PyTorch line given under "Checking a GPU" below.

If training fails with "Failed to find C compiler": on a GPU, PyTorch compiles some
kernels on first use. The backend switches that off, and the report says under
`kernels_compiled_at_run_time` whether that was enough on your PyTorch; if it was not,
install a compiler (in the container: `apt-get update && apt-get install -y gcc`, before
the first `pip install`).

### Checking a GPU

The benchmark's memory measurement and the reference backend's GPU path can be checked on
any machine with a CUDA GPU:

```
python -m pip install -e ".[dev]"
python scripts/gpu_check.py
```

It measures shallow copies of a model, extrapolates to the full depth, then measures the
full depth to see how close the extrapolation was; and it trains, repeats and resumes a
small model on the GPU. It downloads nothing and prints a JSON report. When PyTorch cannot
be loaded or cannot use the GPU, it says why and stops.

#### If it does not run

| What you see | Cause | What to do |
|---|---|---|
| `pip` fails with a path-length `OSError` (Windows) | The Microsoft Store Python installs into a very long path | Create a virtual environment in a short path and install there: `python -m venv C:\llmvenv`, then use `C:\llmvenv\Scripts\python` |
| "PyTorch is a CPU-only build" | On Windows `pip install torch` installs the CPU build | Install a CUDA build first, using the command from [pytorch.org](https://pytorch.org/get-started/locally/) (`torch`, `torchvision` and `torchaudio` together), then `pip install -e ".[dev]"` |
| "An Application Control policy has blocked this file" | Windows Smart App Control, or an organisation's policy, blocks PyTorch's library. It applies to administrators too | Run in a Linux container or WSL2 (below). Turning Smart App Control off may not be reversible without reinstalling Windows, so it is not suggested |
| "built for a newer CUDA version than the NVIDIA driver supports" | The driver is older than the PyTorch build | Update the NVIDIA driver, or install a PyTorch build for an older CUDA version |
| "this PyTorch build only supports ..." or "no kernel image is available" | Recent PyTorch builds have no code for older cards (GTX 10-series and earlier) | Install a build for an older CUDA version, which still covers them (below) |

In a container (Docker Desktop on Windows uses WSL2 and passes the GPU through):

```
docker run --rm --gpus all -v llm-pip-cache:/root/.cache/pip -v <path to this repository>:/src:ro python:3.13-slim bash -c "cp -r /src /work && cd /work && pip install -q -e '.[dev]' && python scripts/gpu_check.py"
```

The repository is mounted read-only and copied inside the container, which is removed
afterwards, so copy the report from the terminal. The install prints nothing for several
minutes while it downloads PyTorch and LLaMA-Factory; `llm-pip-cache` keeps the download for the next run
(`docker volume rm llm-pip-cache` removes it).

For an older card, install a matching PyTorch build before the project, by adding this in
front of the other `pip install` in the command above (or running it in your environment):

```
pip install -q torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 &&
```

`2.14.1` was the newest build for CUDA 12.6 when this was written, and it runs on a GTX
1080 Ti; the versions on offer are listed at <https://download.pytorch.org/whl/cu126/torch/>.
`torchvision` and `torchaudio` are named so that the builds matching that PyTorch are
installed; LLaMA-Factory needs both, and `pip` keeps what is already there.

## Install and run the tests

```
python -m pip install -e ".[dev]"
python -m pytest
```

Installing the project installs LLaMA-Factory and, through it, PyTorch, `transformers` and
PEFT: a download of about 2 GB. The core itself imports none of them, so its rules and
tests run without a GPU. `pip install "llmframework[formats]"` adds the readers for PDF
and Excel files.

## Licence

[Apache-2.0](LICENSE).
