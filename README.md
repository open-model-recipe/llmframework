<p align="center">
  <img src="assets/logo.svg" width="128" height="128" alt="LLM Framework logo: a graphics card with two fans">
</p>

# LLM Framework

A tool for producing language models from a written recipe: adapt an existing checkpoint
(`base`, the default) or train a new model (`scratch`). The data is pinned, the cost is
estimated before anything runs, the training order is reproducible, and a model is only
promoted if it passes the gates the recipe sets.

## Status

What works today, and where it has been run:

- **Raw data conversion**: text, Markdown, HTML, XML, Word, PDF, JSON, CSV and Excel into
  training data, with one command.
- **Recipes**: validated before any compute is spent; several stages, each with its own
  data if needed.
- **Estimates** of VRAM and GPU-hours, checked against measurements on a CUDA GPU.
- **Training** with one command: rollback on a loss spike, exact resume, a tamper-evident
  run record and promotion gates. Run on a CPU and on a CUDA GPU.
- **Two training backends**, chosen for you stage by stage. The reference backend
  (`transformers` + PEFT) does full training and LoRA, on dense and mixture-of-experts
  (MoE) models, and can convert a dense Llama or Mistral checkpoint to MoE. The
  LLaMA-Factory backend adds QLoRA, DPO, KTO and reward models.

Not there yet: a command for estimating (it is run from Python), training on more than one
GPU, and PPO. Every run so far has used a small model on one device; MoE has run on a CPU
only, and the LLaMA-Factory backend against the real engine on a CPU only. The container
image is new and has not been built by the project's tests.

| Read | For |
|---|---|
| this page | installing, the four commands, choosing what to train |
| [docs/WALKTHROUGHS.md](docs/WALKTHROUGHS.md) | **a complete example, commands and recipe, for each way of training** |
| [docs/SPEC.md](docs/SPEC.md) | the rules, each with an ID that a test enforces |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the code is laid out and how a training backend plugs in |
| [docs/REVIEW.md](docs/REVIEW.md) | history: what was unclear in the first draft of the spec and how it was settled |

## Install

There are two ways. The commands are the same in both.

**On your own machine.** Python 3.11 or newer. From a clone of this repository:

```
python -m pip install -e ".[dev]"
```

This installs the project, the readers for PDF and Excel files, the test tools, and the
training libraries (LLaMA-Factory and, through it, PyTorch, `transformers` and PEFT): a
download of about 2 GB. On Windows `pip` installs a PyTorch that cannot use a GPU; see
[If it does not run](#if-it-does-not-run) before training on one. A command is then typed
as `python -m llmframework <command>`, from your project folder.

**In a container**, with nothing installed but Docker. This is the simplest way to use a
GPU on Windows. Build the image once, from a clone of this repository:

```
docker build -t llmframework .
```

A command is then typed as below, from your project folder, which the container sees as
`/work`. `${PWD}` is the current folder in PowerShell; in other shells write `"$PWD"`.

```
docker run --rm --gpus all -v ${PWD}:/work llmframework <command>
```

Leave out `--gpus all` on a machine with no NVIDIA GPU. A graphics card too old for
current PyTorch (GTX 10-series and earlier) needs the image built with an older one:

```
docker build -t llmframework --build-arg TORCH="torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126" .
```

This page writes commands the first way. In a container, replace `python -m llmframework`
with `docker run --rm --gpus all -v ${PWD}:/work llmframework`. Paths in a command are
relative to your project folder.

## Quick start: from raw files to a trained model

Four commands and one file. This example adapts a model to a folder of documents; for
conversations, preferences, training from scratch and MoE, the same steps with a different
recipe are in [docs/WALKTHROUGHS.md](docs/WALKTHROUGHS.md).

You need raw files and a model to adapt: a folder in the `transformers` layout, holding
`config.json`, the weights and `tokenizer.json`. A model from the Hugging Face Hub is
downloaded into one with `hf download <model name> --local-dir checkpoints/base-model`.
The folders can be anywhere; this example uses:

```
my-project/
  raw/            your files, in any folders you like: never changed by the tool
  raw-held-out/   a small set of files kept aside to judge the result
  checkpoints/base-model/     the model to adapt
  recipe.yaml     written by you in step 3
  data/           written by step 1
  eval/           written by step 1
  runs/           written by step 4
```

### 1. Convert the raw files

```
python -m llmframework convert raw --license CC-BY-4.0 --out data
python -m llmframework convert raw-held-out --license CC-BY-4.0 --out eval
```

The first command converts the training files. The second converts the held-out set the
same way into its own folder: a model is judged on data it was not trained on.

`raw` is a file or a folder; every file under a folder is read, and several can be named.
`--out` is a new folder that receives `manifest.json` and `shards/`. `--license` is the
licence of those files (an SPDX identifier such as `Apache-2.0`, `MIT` or `CC-BY-4.0`, or
`LicenseRef-<name>` for your own terms); files given no licence are converted but
quarantined, and are never trained on.

The command prints what it converted, every file or record it rejected and why, and the
**manifest id**: the fingerprint of the converted data, which the recipe names in step 3.

```
Converted 212 of 214 files into 5310 records.
Wrote data/manifest.json and 1 shard(s) under data/shards.

Manifest id (a recipe pins it as data.manifest, in quotes):
  a966d6c96c8b9c22a19c8109e481ce4d58b47ea279700ca43d3e4e56e316d4e3
```

**The command is the same whatever you train.** What differs is what is in your files:
plain text for a `pretrain` stage, conversations for `sft`, and so on
([Raw data in detail](#raw-data-in-detail)). JSON, CSV and Excel files need to say where
the text is unless the field is called `text` (`--map text=description`), and JSON written
for another tool is read by naming its layout (`--format alpaca`, `sharegpt` or `openai`).
`--help` lists every option.

### 2. Get the values the recipe needs for the model

```
python -m llmframework describe checkpoints/base-model --name my-org/base-model
```

This prints the `init` block of a recipe for that model: its revision and tokenizer hash.
`--name` is what the recipe will call the model. To train from scratch instead, describe a
`tokenizer.json`.

### 3. Write the recipe

Save as `recipe.yaml`, with the manifest id from step 1 and the values from step 2:

```yaml
# recipe.yaml
spec: 1
name: my-first-model
init:
  mode: base
  checkpoint: my-org/base-model
  revision: "<revision printed by describe>"
  tokenizer_sha256: "<tokenizer_sha256 printed by describe>"
data:
  manifest: "<manifest id printed by convert>"
  licenses: [CC-BY-4.0, Apache-2.0]  # your data's licence, and the model's own
budget: {max_gpu_hours: 2}           # the run stops when this is spent
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: adapt
    kind: pretrain                   # pretrain: plain text. sft: conversations
    method: lora                     # lora, qlora or full
    max_seq_len: 512                 # tokens per example; longer ones are cut
    params: {batch_size: 8, epochs: 1, checkpoint_every: 100, learning_rate: 2.0e-4}
    exit_gate:                       # what the result must pass to be promoted
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
```

The model's own licence is read from its model card (the `license:` line at the top of
the `README.md` in its folder) and must be on the `licenses` list.

### 4. Train

```
python -m llmframework train recipe.yaml --data data --eval eval --out runs/my-first-model --checkpoint my-org/base-model=checkpoints/base-model
```

`--checkpoint` says where the model the recipe names is. The command first prints which
backend will train each stage, then trains, and ends with the result:

```
Recipe my-first-model: 1 stage(s), written to runs/my-first-model
  adapt: pretrain, lora, on LLaMA-Factory, starting from the recipe's checkpoint

adapt: promoted after 664 steps, 0 rollback(s), 0.41 device-hours
  eval_loss: 2.913 at the start, 2.208 now

Done. The model is in runs/my-first-model/01-adapt/export
```

Before any compute is spent, the run checks the recipe against the tokenizer, the model,
the data and what the backend can do, and reports everything that is wrong at once. During
training a loss spike rolls the run back to the last good checkpoint at half the learning
rate, and a spent budget stops it. Afterwards the result is compared with its starting
point on the held-out set and is `promoted` only if it passes the stage's exit gate.

What it writes:

```
runs/my-first-model/
  01-adapt/
    record.jsonl    everything that happened, each entry chained to the one before
    config/         the settings the backend actually ran with
    checkpoints/    saved during training
    export/         the finished model, if promoted: a complete model that loads like any other
```

If the run is interrupted, run the same command with `--resume` and it continues from the
last checkpoint with the same data order. A folder that already holds a run is never
written over. `python -m llmframework train --help` lists every option.

**Which backend trains a stage** is chosen for you. With a GPU: LLaMA-Factory, except for
training from scratch and MoE models, which the reference backend does. Without a GPU the
run can only be a small one, so the reference backend is used where it can be; a stage
only LLaMA-Factory can run (`qlora`, `dpo`, `kto`, `reward_model`) then needs
`precision: fp32` in its `params`. `--backend reference` or `--backend llamafactory`
overrides the choice.

## Choosing what to train

**Most models need one stage.** To adapt an existing model to your own conversations, one
`sft` stage with `lora` is the whole recipe (`qlora` if memory is short). More stages are
for when you want more than one kind of change, and then the order matters.

### The stages, in the order they go

| Order | Stage `kind` | What it teaches | Data it needs | Use it when |
|---|---|---|---|---|
| 1 | `pretrain` | Knowledge and language: to continue text like yours | Plain text (`text` records) | The model does not know your subject or language; or you are training a new model |
| 2 | `sft` | Behaviour: how to answer, in what form | Conversations (`messages` records) | You have examples of the answers you want. The usual, and often the only, stage |
| 3 | `dpo` | Preference: which of two answers is better | A prompt with a `chosen` and a `rejected` reply | You have pairs of better and worse answers to the same prompt |
| 3 | `kto` | The same, from single ratings | A conversation whose last reply is marked wanted or not (`label`) | You only have a thumbs-up or thumbs-down on single answers |
| side | `reward_model` | Nothing in the model itself: it produces a separate scorer of answers | The same pairs as `dpo` | You want a model that scores answers |

Why this order:

- **`pretrain` first.** It changes the model most and teaches what the model knows, not
  how it behaves. Run after `sft`, plain text would wear away the answering behaviour.
- **`sft` second.** It shapes how the knowledge is used. It needs far less data than
  `pretrain`.
- **`dpo` or `kto` last.** They only shift which answers the model prefers, so they need
  a model that can already answer. Pick one of the two by the data you have.
- **`reward_model` is a branch, not a step.** Its result is a scorer, so no stage can start
  from it; the stage written after it says which stage it carries on from (`starts_from`).

Leave out any stage you have no data for. Each stage is promoted only if it passes its
exit gate, and the recipe stops at the first one that does not.

ORPO and SimPO are variants of `dpo`: set `params.pref_loss` to `orpo` or `simpo`. PPO is
not available (LLaMA-Factory 0.9.5 cannot run it with the libraries it installs). The spec
also names `distillation`, `constitutional_rlaif`, `honesty_calibration`, `agentic_rl` and
`context_extension`; recipes check their rules, but no backend trains them yet.

### The training methods

| `method` | What is trained | Memory | Use it when |
|---|---|---|---|
| `full` | Every weight of the model | Highest: the weights, a gradient for each and the optimizer's state, about four times the model | Training from scratch; the first stage after converting to MoE; a lot of data and a deep change |
| `lora` | Small added matrices (about 0.5% of the model); the original weights are frozen | The model once, plus working memory | Adapting a checkpoint. The default for `base` recipes |
| `qlora` | The same as `lora`, with the frozen weights held in 4-bit | Lowest: about a quarter of the weights | The model does not fit with `lora`. LLaMA-Factory backend only |

A `lora` or `qlora` stage exports a whole model with the added matrices merged in, so any
method can follow any other. LLaMA-Factory's freeze-tuning, OFT and QOFT are not available
through this tool yet.

### What works with what

| Stage `kind` | Reference backend | LLaMA-Factory backend |
|---|---|---|
| `pretrain` | `full`, `lora` | `full`, `lora`, `qlora` |
| `sft` | `full`, `lora` | `full`, `lora`, `qlora` |
| `dpo` (and ORPO, SimPO) | no | `full`, `lora`, `qlora` |
| `kto` | no | `full`, `lora`, `qlora` |
| `reward_model` | no | `full`, `lora`, `qlora` |
| PPO | no | no |
| Training from scratch | yes: the first stage is `full` | no; it can run the later stages |
| MoE models, and converting to MoE | yes: the first stage after converting is `full` | no |

Different stages of one recipe can use different backends. On the real LLaMA-Factory
engine these have been run: `sft` with all three methods, `pretrain` with `lora`, `dpo` and
`reward_model` with `full` and `lora`, and `kto` with `lora`. The other combinations are
handed to the engine in the same way but have not been run.

Other rules a recipe is checked against before it runs:

- Each stage trains on one kind of record (the table above); any other is refused. A
  stage whose data differs from the recipe's pins its own manifest.
- The context length (`max_seq_len`) never shrinks from a stage to the one after it, and
  grows by at most four times.
- An MoE model needs `min_router_entropy` in its guardrail.

### What it costs

Memory depends on the method, the size of the model, the context length and the batch
size. These are this tool's own estimates for a context of 2048 tokens and a batch of one,
with 16-bit weights; they are computed, not yet measured at these sizes:

| | 1.2 billion parameters | 7.3 billion parameters |
|---|---|---|
| `full` | about 12.5 GiB | about 67.5 GiB |
| `lora` | about 5.4 GiB | about 24.4 GiB |
| `qlora` | about 3.6 GiB | about 13.5 GiB |

- A longer context or a larger batch adds working memory in proportion.
- A `dpo` or `kto` stage reads two replies for each example, so allow about twice the
  working memory of an `sft` stage, and with `full` a second, frozen copy of the model to
  compare against. The estimator does not count this yet.
- Time grows with the number of training tokens times the size of the model. In the
  estimator `lora` and `qlora` take about two-thirds of the time of `full`.

Do not rely on a table: [Estimating VRAM and GPU-hours](#estimating-vram-and-gpu-hours)
measures your own model, context and batch size on your own GPU in about a minute.

### Common recipes

Each has a complete walkthrough, commands and recipe, in
[docs/WALKTHROUGHS.md](docs/WALKTHROUGHS.md).

| You have | Stages | Walkthrough |
|---|---|---|
| Example conversations, and a model to adapt | `sft` (`lora`, or `qlora` if memory is short) | 1, 2 |
| Documents, and a model that should know them | `pretrain` (`lora`), then `sft` if you also have conversations | 3 |
| Conversations, and pairs of better and worse answers | `sft`, then `dpo` | 4 |
| Conversations, and thumbs-up or thumbs-down ratings | `sft`, then `kto` | 4 |
| A lot of text, and no model | `pretrain` (`full`) from scratch, then `sft` | 5, 6 for MoE |
| A dense model you want as MoE | convert it and train with `full`, then `sft` (`lora`) | 7 |

## Raw data in detail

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
source with no licence is kept but quarantined, and a misspelt one is an error. Files with
different licences are never mixed in one shard.

Legacy binary Word files (`.doc`) are not read: they are rejected as `needs_conversion`, so
save them as `.docx` first. Scanned PDFs need OCR, which the tool does not do. Anything a
file cannot give is reported with a reason; nothing is dropped silently.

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

Sources that differ in licence, layout or field names go in one JSON file, with paths
relative to that file:

```json
[
  {"path": "wiki", "license": "CC-BY-SA-4.0"},
  {"path": "handbook.pdf", "license": "CC-BY-4.0"},
  {"path": "chats.json", "license": "MIT", "format": "sharegpt"},
  {"path": "tickets.csv", "license": "Apache-2.0", "mapping": {"text": "description"}}
]
```

```
python -m llmframework convert --sources raw/sources.json --out data
```

The same from Python:

```python
from pathlib import Path
from llmframework.ingest import Source, convert

report = convert(
    [
        Source(Path("raw/wiki"), license="CC-BY-SA-4.0"),  # a folder: every file under it
        Source(Path("raw/chats.json"), license="MIT", format="sharegpt"),
        Source(Path("raw/tickets.csv"), license="Apache-2.0", mapping={"text": "description"}),
    ],
    Path("data"),
)
print(report.manifest.id, report.records, report.rejections)
```

Converting the same files again gives the same manifest id. The output folder must be new:
a conversion is never written over an earlier one.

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

## Recipes in detail

A recipe is a mapping, normally kept as YAML. [docs/SPEC.md](docs/SPEC.md) §3 lists every
field; a misspelt field is an error that names the closest valid one.

- `init`: `mode: base` with a checkpoint, its revision and tokenizer hash; or
  `mode: scratch` with a `blueprint` (the model's sizes), a tokenizer hash, a seed and a
  learning-rate schedule.
- `data`: the manifest id, and the licences the model may be trained on.
- `budget` and `abort`: when the run stops, and what counts as a loss spike. Both required.
- `stages`: one or more, run in order. Each has a `kind` (`pretrain`, `sft`, and on
  LLaMA-Factory `dpo`, `kto`, `reward_model`), a `method` (`full`, `lora`, and on
  LLaMA-Factory `qlora`), a context length and an exit gate.

A complete recipe for each way of training is in
[docs/WALKTHROUGHS.md](docs/WALKTHROUGHS.md).

### Stages with their own data, and branches

A stage trains on the recipe's data unless it pins its own manifest, and starts from the
stage before it unless `starts_from` names an earlier stage (or `init`). So one recipe can
train on conversations, then on preferences, with a reward model as a side branch:

```yaml
data: {manifest: "<id of the conversations>", licenses: [Apache-2.0]}
stages:
  - {name: sft, kind: sft, ...}
  - {name: scorer, kind: reward_model, data: {manifest: "<id of the preferences>"}, ...}
  - {name: dpo, kind: dpo, starts_from: sft, data: {manifest: "<id of the preferences>"}, ...}
```

Give `train` every converted folder, with its held-out folder in the same position:

```
python -m llmframework train recipe.yaml --data data/chats --eval eval/chats --data data/prefs --eval eval/prefs --out runs/specialist --checkpoint my-org/base-model=checkpoints/base-model
```

Each stage is given the dataset whose manifest it pins, and all of them are checked before
the first stage trains.

### Mixture-of-experts models

A `scratch` recipe builds an MoE model by saying so in its blueprint, and a `base` recipe
adapts an MoE checkpoint (Mixtral or Qwen2-MoE style) like any other:

```yaml
init:
  mode: scratch
  blueprint:
    family: moe
    moe: {experts: 8, top_k: 2}      # 8 experts per layer, each token sent to 2 of them
    vocab_size: 32000
    d_model: 512                     # ... and the other sizes, as for a dense model
abort: {loss_spike_factor: 3.0, on_nan: rollback, min_router_entropy: 0.5}
stages:
  - name: pretrain
    kind: pretrain
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
      - {metric: router_entropy, higher_is_better: true, floor: 0.6}
```

A dense Llama or Mistral checkpoint is converted to MoE with a transform:

```yaml
init:
  mode: base
  checkpoint: my-org/base-model
  transforms:
    - {kind: moe_upcycle, experts: 8, top_k: 2, acknowledge: architecture-change}
```

Every layer's feed-forward block becomes `experts` copies of itself behind a new router.
The converted model starts out computing exactly what the dense one did, which the backend
checks before training it; training then tells the experts apart. The first stage after a
conversion must use `method: full`, because the router has never been trained. Other
architectures are refused: there is no MoE model in `transformers` to put their weights in.

`min_router_entropy` is required for an MoE model. At every step the backend reports how
the router spread the tokens over the experts in its least balanced layer; if that falls
below the threshold (1.0 is perfectly even, 0.0 is one expert taking everything) the run
rolls back, exactly as for a loss spike. Evaluation reports the same measure on the
held-out set as `router_entropy`, so an exit gate can refuse a model whose experts went
unused. MoE models are trained by the reference backend only: LLaMA-Factory cannot report
the load.

## Training with LLaMA-Factory

The reference backend is simple and runs on one device.
[LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) is the engine for real-size
models, and adds QLoRA and the preference stages. It is installed with this project, along
with what it needs (PyTorch, `transformers`, PEFT) and `bitsandbytes` for QLoRA, so there
is nothing else to set up. `train` uses it for every stage it can run when there is a GPU;
`--backend llamafactory` uses it for every stage regardless.

The backend starts LLaMA-Factory as a separate program and never imports it. From Python
it is `LlamaFactoryBackend(checkpoints={...})`, passed to `run_recipe` like the reference
backend; `command=["/path/to/llamafactory-cli"]` uses a LLaMA-Factory installed somewhere
else.

A stage's `kind` may be `pretrain`, `sft`, `dpo`, `kto` or `reward_model`, its `method`
`full`, `lora` or `qlora`, and `params.extra` passes any other LLaMA-Factory setting
through, for example `{"use_dora": true}`. A `dpo` stage (`params.pref_loss` picks the
variant: `sigmoid`, `ipo`, `orpo`, `simpo`, ...) and a `kto` stage are measured against the
model they started from; a `reward_model` stage is a branch of its recipe (nothing can
start from it), and its export is a model with a value head. PPO is not available:
LLaMA-Factory 0.9.5 cannot run it with the libraries it installs. The core stays in charge:
the engine is handed the data in the recipe's order and told not to shuffle, every step's
loss is judged as it is logged, a loss spike stops the engine and restarts it from the last
good checkpoint, and promotion is still decided by the stage's exit gate. The engine runs
offline on one GPU. Different stages of one recipe can use different backends.

To check the backend on your own machine:

```
python scripts/llamafactory_check.py
```

It builds a small model, trains it through the backend with LoRA, full training, LoRA in
bf16 and QLoRA, resumes a run from the engine's checkpoint, restarts one as a rollback
would, stops one part-way, and trains DPO, KTO and reward-model stages. A case that fails
is reported and the check goes on (`--only dpo,kto` runs some of them); it downloads
nothing and prints a JSON report. With the container image from [Install](#install):

```
docker run --rm --gpus all --entrypoint python llmframework /opt/llmframework/scripts/llamafactory_check.py
```

If training fails with "Failed to find C compiler": on a GPU, PyTorch compiles some
kernels on first use. The backend switches that off, and the report says under
`kernels_compiled_at_run_time` whether that was enough on your PyTorch; if it was not,
install a C compiler (the container image has one).

## Checking a GPU

The benchmark's memory measurement and the reference backend's GPU path can be checked on
any machine with a CUDA GPU:

```
python scripts/gpu_check.py
```

It measures shallow copies of a model, extrapolates to the full depth, then measures the
full depth to see how close the extrapolation was; and it trains, repeats and resumes a
small model on the GPU. It downloads nothing and prints a JSON report. When PyTorch cannot
be loaded or cannot use the GPU, it says why and stops.

### If it does not run

| What you see | Cause | What to do |
|---|---|---|
| `pip` fails with a path-length `OSError` (Windows) | The Microsoft Store Python installs into a very long path | Create a virtual environment in a short path and install there: `python -m venv C:\llmvenv`, then use `C:\llmvenv\Scripts\python` |
| "PyTorch is a CPU-only build" | On Windows `pip install torch` installs the CPU build | Install a CUDA build first, using the command from [pytorch.org](https://pytorch.org/get-started/locally/) (`torch`, `torchvision` and `torchaudio` together), then `pip install -e ".[dev]"` |
| "An Application Control policy has blocked this file" | Windows Smart App Control, or an organisation's policy, blocks PyTorch's library. It applies to administrators too | Use the container image ([Install](#install)), or WSL2. Turning Smart App Control off may not be reversible without reinstalling Windows, so it is not suggested |
| "built for a newer CUDA version than the NVIDIA driver supports" | The driver is older than the PyTorch build | Update the NVIDIA driver, or install a PyTorch build for an older CUDA version |
| "this PyTorch build only supports ..." or "no kernel image is available" | Recent PyTorch builds have no code for older cards (GTX 10-series and earlier) | Install a build for an older CUDA version, which still covers them (below); in a container, build the image with it |

With the container image from [Install](#install) (Docker Desktop on Windows uses WSL2
and passes the GPU through):

```
docker run --rm --gpus all --entrypoint python llmframework /opt/llmframework/scripts/gpu_check.py
```

The container is removed afterwards, so copy the report from the terminal.

For an older card, build the image with the older PyTorch as [Install](#install) shows, or
on your own machine install it before the project:

```
pip install torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

`2.14.1` was the newest build for CUDA 12.6 when this was written, and it runs on a GTX
1080 Ti; the versions on offer are listed at <https://download.pytorch.org/whl/cu126/torch/>.
`torchvision` and `torchaudio` are named so that the builds matching that PyTorch are
installed; LLaMA-Factory needs both, and `pip` keeps what is already there.

## Using it from Python

The `train` command is a thin layer over `run_recipe`, which gives a program the same run
with each stage's result as an object:

```python
from pathlib import Path

import yaml

from llmframework.backends.reference import ReferenceBackend
from llmframework.manifest import load_manifest
from llmframework.recipe import parse_recipe
from llmframework.run import run_recipe

recipe = parse_recipe(yaml.safe_load(Path("recipe.yaml").read_text(encoding="utf-8")))
result = run_recipe(
    recipe,
    backend=ReferenceBackend(checkpoints={"my-org/base-model": Path("checkpoints/base-model")}),
    manifest=load_manifest(Path("data/manifest.json")), data_root=Path("data"),
    eval_manifest=load_manifest(Path("eval/manifest.json")), eval_root=Path("eval"),
    out_dir=Path("runs/my-first-model"),
)
print(result.status, result.checkpoint)
for stage in result.stages:
    print(stage.stage, stage.status, stage.rollbacks, stage.gpu_hours)
```

`backend` may also be a mapping from stage name to backend, `datasets` a list of
`Dataset(manifest, root, eval_manifest, eval_root)` when stages pin different data, and
`resume=True` continues an interrupted run.

## Run the tests

```
python -m pytest
```

The rules of the core are tested without a GPU. Tests that train a model use a tiny one on
the CPU and are skipped when PyTorch is not installed.

## Licence

[Apache-2.0](LICENSE).
