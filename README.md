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
  training data, with one command, from a file, a folder or an archive, wherever it is. Books and other long documents are split into records
  that fit a stage's context, and PDF text is cleaned of headers, footers and hyphenation.
  Three collections have a converter of their own: a Stack Exchange data dump (questions
  and answers), Project Gutenberg books, and the documentation of Git repositories.
- **Fetching**: one command downloads the most-starred GitHub repositories that match a
  search, each with its own licence recorded, ready to convert.
- **Fixed folders**: raw data is in `raw/` and `raw-held-out/`, converted data in `data/`
  and `eval/`, and `convert` writes to the one that belongs to what it was given.
- **One install command** that brings in everything and checks it, GPU included.
- **Recipes**: written for you from your data and model by one command, and validated
  before any compute is spent; several stages, each with its own data if needed.
- **Estimates** of VRAM and GPU-hours, checked against measurements on a CUDA GPU.
- **Training** with one command: rollback on a loss spike, exact resume, a tamper-evident
  run record and promotion gates. Run on a CPU and on a CUDA GPU.
- **Two training backends**, chosen for you stage by stage. The reference backend
  (`transformers` + PEFT) does full training and LoRA, on dense and mixture-of-experts
  (MoE) models, and can convert a dense Llama or Mistral checkpoint to MoE. The
  LLaMA-Factory backend adds QLoRA, DPO, KTO and reward models.
- **MatMul-free models** (ternary weights, no attention) as a third kind of model beside
  dense and MoE: trained from scratch or from a released checkpoint, by this project's own
  code anywhere, and by their authors' GPU kernels where those run.
- **Ternary experts**: an existing model keeps everything it has in full precision and
  gains routed experts with ternary weights, which alone are trained. A `pack` command
  then writes the model for running, with each expert an eighth of its 16-bit size.

Not there yet: a command for estimating (it is run from Python), training on more than one
GPU, and PPO.

What has not been tried: every run so far has been a test run, with a test-sized model on
one device. MoE has run on a CPU only. MatMul-free models have been trained on a CPU
only, by this project's own code: their authors' GPU kernels have not been run here, on
Linux or on Windows, and no released checkpoint has been loaded yet
([`scripts/matmulfree_check.py`](scripts/matmulfree_check.py) checks both). Ternary experts
have been added to small models with random weights only, on a CPU: no released
checkpoint has been given them (one laid out like a release has: 16-bit weights, tied
embeddings, a licence named in its card), nothing says yet how good the result is, and no
GPU memory has been measured
([`scripts/ternary_experts_check.py`](scripts/ternary_experts_check.py) measures it).
The converters for collections have been run on
small samples made for the tests, not yet on a whole Stack Overflow dump or a whole
Gutenberg library. `install.py` has set up a fresh Python on Windows; the container image,
which it also builds, has not been built yet.

| Read | For |
|---|---|
| this page | installing, the commands, choosing what to train |
| [docs/WALKTHROUGHS.md](docs/WALKTHROUGHS.md) | **a complete example, commands and recipe, for each way of training** |
| [docs/SPEC.md](docs/SPEC.md) | the rules, each with an ID that a test enforces |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the code is laid out and how a training backend plugs in |
| [docs/REVIEW.md](docs/REVIEW.md) | history: what was unclear in the first draft of the spec and how it was settled |

## Install

Install once, then every task is one command. There are two ways, and the commands that
follow are the same in both. You need a clone of this repository either way.

**On your own machine** (Windows or Linux), with Python 3.11 or newer:

```
python install.py
```

This installs everything a command needs into the Python that runs it: the project, the
training libraries (LLaMA-Factory and, through it, PyTorch, `transformers` and PEFT), the
readers for PDF and Excel files, PyYAML and the test tools. It is a download of about
2 GB, shown as it goes. It ends by checking each part, and whether PyTorch can use your
GPU, and says `Ready` when every command can run:

```
Installed with this Python:
  llmframework   0.1.0
  PyTorch        2.14.1+cu126
  ...
GPU: NVIDIA GeForce GTX 1080 Ti. PyTorch can train on it.

Ready. Commands are typed as:  python -m llmframework <command>   (fetch, convert, recipe, train, upcycle, pack, generate, describe)
```

| Option | Use it when |
|---|---|
| `--older-gpu` | The card is a GTX 10-series or earlier, which current PyTorch no longer supports |
| `--torch "..."` | The check says PyTorch cannot use your GPU: give the build [pytorch.org](https://pytorch.org/get-started/locally/) names for your card, as you would give it to `pip`. On Windows `pip` installs a build with no GPU support unless told otherwise |
| `--check` | You only want the check, with nothing installed |
| `--no-mmfreelm` | You do not want the GPU kernels for MatMul-free models (below) |

Last, it installs the GPU kernels that train a [MatMul-free model](#matmul-free-models)
faster: the `mmfreelm` package of the model's authors, from its repository (which needs
`git`), and on Windows the Triton build it needs. They run on Linux with an NVIDIA GPU,
and on Windows with an RTX 30-series card or newer (an RTX 20-series one only with
PyTorch 2.6 or older); nowhere on a GTX 10-series card. Where they cannot run they are not
installed, the script says why, and nothing else is affected: such a model is then trained
by this project's own code.

One thing `pip` cannot install: the [7-Zip](https://www.7-zip.org) program, which is needed
only to read `.7z` archives, such as a Stack Exchange data dump. The check says whether it
was found. The container image has it.

A command is then typed as `python -m llmframework <command>`, from your project folder.

**In a container**, with nothing installed but Docker. Building the image is the
installation, and it runs the same script and the same check:

```
docker build -t llmframework .
```

A command is then typed as below, from your project folder, which the container sees as
`/work`. `${PWD}` is the current folder in PowerShell; in other shells write `"$PWD"`.

```
docker run --rm --gpus all -v ${PWD}:/work llmframework <command>
```

Leave out `--gpus all` on a machine with no NVIDIA GPU. For a GTX 10-series or earlier
card, build the image with the older PyTorch:

```
docker build -t llmframework --build-arg TORCH="torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126" .
```

This page writes commands the first way. In a container, replace `python -m llmframework`
with `docker run --rm --gpus all -v ${PWD}:/work llmframework`. Paths in a command are
relative to your project folder.

The image holds the code it was built from. After a `git pull`, either build it again,
or have the container use the code in your project folder by adding
`-e PYTHONPATH=/work/src` (when the project folder is the repository itself):

```
docker run --rm --gpus all -e PYTHONPATH=/work/src -v ${PWD}:/work llmframework <command>
```

Without one of the two, a command or option added since the image was built is refused
as "invalid choice" or "unrecognized arguments".

So far the project has been run on Windows, and on Linux inside a container. Both are
meant to work; Linux outside a container has not been tried yet.

## Quick start: from raw files to a trained model

Three commands. This example adapts a model to a folder of documents; for
conversations, preferences, training from scratch and MoE, the same steps with a different
recipe are in [docs/WALKTHROUGHS.md](docs/WALKTHROUGHS.md).

You need raw files and a model to adapt: a folder in the `transformers` layout, holding
`config.json`, the weights and `tokenizer.json`. A model from the Hugging Face Hub is
downloaded into one with
`python -m huggingface_hub.cli.hf download <model name> --local-dir checkpoints/base-model`
(the Hub's own `hf` command, run through Python so that it is found wherever it was installed).
A project is one folder, and what is in it has a fixed place:

```
my-project/
  raw/            raw training data: your files, in any folders you like, and what `fetch` downloads. Never changed by the tool
  raw-held-out/   raw data kept aside to judge the result
  data/           converted training data, written by step 1 (`convert`)
  eval/           converted held-out data, written by step 1
  checkpoints/base-model/     the model to adapt
  recipe.yaml     written by step 2
  runs/           written by step 3
```

Raw data always goes in `raw/` and `raw-held-out/`, and what is made of it in `data/`
and `eval/`. Run commands from the project folder. `convert` then needs no `--out`: what
is in `raw/` is converted into `data/`, and what is in `raw-held-out/` into `eval/`,
under the name of the file or folder it was given:

| Converted | Written to |
|---|---|
| `raw` (everything in it) | `data` |
| `raw-held-out` | `eval` |
| `raw/chats.jsonl` | `data/chats` |
| `raw-held-out/chats.jsonl` | `eval/chats` |
| `raw/stackoverflow.com.7z` | `data/stackoverflow.com` (and `eval/stackoverflow.com` with `--set part=held_out`) |
| `--sources raw/github/sources.json` | `data/github` |

`--out DIR` still names another folder, and is needed for raw data kept somewhere else.
The examples below name it, so that each reads on its own.

### 1. Convert the raw files

```
python -m llmframework convert raw --license CC-BY-4.0 --out data
python -m llmframework convert raw-held-out --license CC-BY-4.0 --out eval
```

The first command converts the training files. The second converts the held-out set the
same way into its own folder: a model is judged on data it was not trained on.

**What to convert is the first thing in the command, and it is yours to set**: a file, a
folder (every file under it is read), or an archive of either (`.zip`, `.tar`, `.tar.gz`,
`.7z`), which is read without being unpacked. It can be anywhere on the machine, and
several can be named:

```
python -m llmframework convert D:/library/handbook.pdf D:/library/manuals D:/downloads/papers.zip --license CC-BY-4.0 --out data
```

`--out` is a new folder that receives `manifest.json` and `shards/`; without it, the
folder is [the one that belongs to the raw data](#quick-start-from-raw-files-to-a-trained-model). `--license` is the
licence of those files (an SPDX identifier such as `Apache-2.0`, `MIT` or `CC-BY-4.0`, or
`LicenseRef-<name>` for your own terms); files given no licence are converted but
quarantined, and are never trained on.

The command prints what it converted, every file or record it rejected and why, and the
**manifest id**: the fingerprint of the converted data, which the recipe names.

```
Converted 212 of 214 files into 5310 records.
Wrote data/manifest.json and 1 shard(s) under data/shards.

Manifest id (a recipe pins it as data.manifest, in quotes):
  a966d6c96c8b9c22a19c8109e481ce4d58b47ea279700ca43d3e4e56e316d4e3
```

**The command is the same whatever you train.** What differs is what is in your files:
plain text for a `pretrain` stage, conversations for `sft`, and so on
([Raw data in detail](#raw-data-in-detail)). Books and other long documents are split into
records that fit a stage's context
([Books and other long documents](#books-and-other-long-documents)). JSON, CSV and Excel
files need to say where the text is unless the field is called `text`
(`--map text=description`), and JSON written for another tool is read by naming the layout
it is already in (`--format alpaca`, `sharegpt` or `openai`). `--help` lists every option.

### 2. Write the recipe

```
python -m llmframework recipe --data data --eval eval --checkpoint my-org/base-model=checkpoints/base-model
```

A recipe says what to train, on what, and what the result must pass. This command writes
it, as `recipe.yaml`, from what you already have:

- **A stage for each `--data` folder**, chosen by what the folder holds: text gives a
  `pretrain` stage, conversations `sft`, preferences `dpo`, ratings `kto`. With several
  folders the stages are put in that order, whatever order you name them in.
- **The values a recipe pins**, read from the folders so that nothing is copied by hand:
  the manifest id of each dataset, the model's revision and tokenizer hash, and the
  licences of the data and of the model.
- `--checkpoint` is the model to adapt, as `NAME=FOLDER`: the name is what the recipe
  calls it. `--eval` is not part of the recipe; it is only used to print the next command.

It prints the stages it chose and the `train` command to type next. What it wrote:

```yaml
# recipe.yaml, written by `llmframework recipe` for the data and the model named on its command line.
# Change anything you like: `train` checks the whole recipe before it trains.
spec: 1
name: base-model-tuned
init:
  mode: base
  checkpoint: my-org/base-model
  revision: "<the model's revision>"
  tokenizer_sha256: "<the hash of its tokenizer>"
data:
  manifest: "<the manifest id of data>"
  licenses: [CC-BY-4.0, Apache-2.0]
budget: {max_gpu_hours: 24}
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: pretrain
    kind: pretrain
    method: lora
    max_seq_len: 1024
    params: {batch_size: 4, epochs: 1, checkpoint_every: 332, learning_rate: 0.0001}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
```

The choices that are yours are options of the command:

| Option | Default | Chooses |
|---|---|---|
| `--method` | `lora` | `lora`, `qlora` (least memory, needs a GPU) or `full` ([The training methods](#the-training-methods)) |
| `--max-seq-len` | 1024, or what the model can read if that is less | Tokens per example; longer ones are cut |
| `--batch-size` | 4 | Examples in a step. Preference stages use half. The first stage of a new model defaults to 16, and of a model converted to MoE to 8 |
| `--max-gpu-hours` | 24 | The budget: the run stops when it is spent |
| `--name` | the model's name with `-tuned` | The recipe's name, and the run's folder |
| `--tokenizer FILE` | | In place of `--checkpoint`: train a new model from scratch, with that tokenizer. `--d-model`, `--n-layers` and `--n-heads` are its size |
| `--moe N` | | A mixture-of-experts model with N experts: a new one, or the checkpoint converted to one |
| `--matmulfree` | | With `--tokenizer`: the new model is a [MatMul-free model](#matmul-free-models). Every stage is then `full`, whatever `--method` says |
| `--ternary-experts N` | | With `--checkpoint`: add N [ternary experts](#ternary-experts) beside every layer's MLP, and train them alone |
| `--out` | `recipe.yaml` | The file to write. An existing file is never written over |

Everything else is in the file, which is an ordinary recipe: edit it freely
([Recipes in detail](#recipes-in-detail)). The model's own licence is read from its model
card (the `license:` line at the top of the `README.md` in its folder; a card that says
`license: other` and names it in `license_name` is read as `LicenseRef-<that name>`); the
command says so if there is none. To see a model's values without writing a recipe, use the `describe`
command.

### 3. Train

```
python -m llmframework train recipe.yaml --data data --eval eval --out runs/base-model-tuned --checkpoint my-org/base-model=checkpoints/base-model
```

This is the line step 2 printed. `--checkpoint` says where the model the recipe names is.
The command first prints which backend will train each stage, then trains, and ends with
the result:

```
Recipe base-model-tuned: 1 stage(s), written to runs/base-model-tuned
  pretrain: pretrain, lora, on LLaMA-Factory, starting from the recipe's checkpoint

pretrain: promoted after 1328 steps, 0 rollback(s), 0.83 device-hours
  eval_loss: 2.913 at the start, 2.208 now

Done. The model is in runs/base-model-tuned/01-pretrain/export
```

Before any compute is spent, the run checks the recipe against the tokenizer, the model,
the data and what the backend can do, and reports everything that is wrong at once. During
training a loss spike rolls the run back to the last good checkpoint at half the learning
rate, and a spent budget stops it. Afterwards the result is compared with its starting
point on the held-out set and is `promoted` only if it passes the stage's exit gate.

What it writes:

```
runs/base-model-tuned/
  01-pretrain/
    record.jsonl    everything that happened, each entry chained to the one before
    config/         the settings the backend actually ran with
    checkpoints/    saved during training
    export/         the finished model, if promoted: a complete model that loads like any other
```

If the run is interrupted, run the same command with `--resume` and it continues from the
last checkpoint with the same data order. A folder that already holds a run is never
written over. `python -m llmframework train --help` lists every option.

**Which backend trains a stage** is chosen for you. With a GPU: LLaMA-Factory, except for
training from scratch, MoE models and MatMul-free models, which the reference backend does. Without a GPU the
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

### From the data you have to the stages

Sort your data by what it is, not by where it came from. Each kind feeds one stage, and
the stages run in this order:

| Order | Your data | Examples | Convert with | Gives | Stage |
|---|---|---|---|---|---|
| first | Books and other long-form text | Project Gutenberg, PDFs, Word files, web pages | `--format gutenberg` for Gutenberg; nothing extra for the rest | text records, split to fit | `pretrain` |
| first | Reference material | The documentation of Git repositories, manuals, API references | `--format docs` for repositories; nothing extra for the rest | text records, split to fit | `pretrain`, with the books or as a stage of its own after them |
| second | Questions with a good answer | A Stack Exchange data dump, support tickets | `--format stackexchange` | conversations | `sft` |
| third | Questions with a better and a worse answer | The same dump: a well voted answer against a poorly voted one | `--format stackexchange --set records=preferences` | preferences | `dpo` |
| third | Answers marked good or bad | Thumbs-up and thumbs-down logs | nothing extra | feedback | `kto` |

Why this order for such a mix: the books and documentation give the model the knowledge
(`pretrain`); the questions and answers then teach it to use that knowledge to answer
(`sft`), which it could not do well without the knowledge; and the votes, last, steer it
towards the kind of answer people rated higher (`dpo`). General text goes before
specialist text when they are separate stages, so the specialist material is what the
model saw most recently.

Each row is a separate conversion into its own folder, and each stage names its folder's
manifest id. A question-and-answer site therefore gives two datasets from the same
export: conversations for `sft`, and preference pairs for `dpo`. Documents alone give
only text: turning them into questions and answers needs a model to write them, which
this tool does not do yet.

[Collections with a converter of their own](#collections-with-a-converter-of-their-own)
has the commands for each, and
[walkthrough 8](docs/WALKTHROUGHS.md#8-books-documentation-and-a-question-and-answer-site)
is the whole of it, from the downloads to the trained model.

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
| MatMul-free models | yes: `pretrain` and `sft`, with `full` only | no |
| Ternary experts added to a model | yes: `pretrain` and `sft`, with `full` (the experts alone, or everything) | no |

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
- A MatMul-free model is trained with `full` at every stage, and cannot be converted to MoE.
- A model with ternary experts is trained with `full`; `trainable: experts` in a stage's
  `params` trains the experts and their routers and leaves the rest as it was.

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
| A lot of text, and the wish for a MatMul-free model | `pretrain` (`full`) from scratch, then `sft` (`full`) | 9 |
| A model you want more capacity in, for little extra memory | add ternary experts and train them alone (`full`), then `pack` | 10 |
| Books, documentation and a Stack Exchange dump | `pretrain`, then `sft`, then `dpo` | 8 |

## Raw data in detail

### What can be converted

| Your files | Suffixes | Become | Need |
|---|---|---|---|
| Plain text, Markdown, reStructuredText | `.txt` `.text` `.md` `.markdown` `.rst` | text records, as written | |
| DocBook SGML | `.sgml` | text records: the text without its tags, listings kept as code | |
| HTML | `.html` `.htm` | text records: the visible text, no scripts, styles or navigation | |
| Word | `.docx` | text records: body paragraphs and table cells | |
| PDF | `.pdf` | text records: the text of the pages, without running headers, footers and page numbers | `pypdf` |
| XML | `.xml` | text records: one per file, or per element named in a mapping | |
| JSON, JSON Lines | `.json` `.jsonl` `.ndjson` | one record per object, of any kind | a `text` or `messages` field, a mapping, or a named layout |
| CSV, TSV | `.csv` `.tsv` | one record per row | a `text` column, a mapping, or the Alpaca layout |
| Excel | `.xlsx` `.xlsm` `.xls` | one record per row, sheet by sheet | `openpyxl` / `xlrd`, and a `text` column or a mapping |
| An archive of any of these | `.zip` `.tar` `.tar.gz` `.tgz` `.tar.bz2` `.tar.xz` `.7z` | what each file in it becomes; every record names the file it came from | for `.7z`, the 7-Zip program |

Documents (the first six rows) become **text records**, which train a `pretrain` stage:
the model learns what the documents say. They do not become questions and answers; for an
`sft` stage you need conversations, which come from JSON, CSV or Excel files, or from a
Stack Exchange data dump ([below](#collections-with-a-converter-of-their-own)).

A folder is read whole, except what is inside a folder whose name begins with a dot
(`.git`, `.github`). An archive is read the same way, one file at a time, so it needs no
room to be unpacked; only a `.7z` archive of many files is unpacked, into the system's
temporary folder, and removed afterwards. Python cannot read `.7z` itself: the
[7-Zip](https://www.7-zip.org) program does it, and `python install.py` says whether it
found one. An archive inside an archive is not read.

Licences are SPDX identifiers (`Apache-2.0`, `CC-BY-4.0`, ...) or `LicenseRef-<name>`; a
source with no licence is kept but quarantined, and a misspelt one is an error. Files with
different licences are never mixed in one shard.

Not read: legacy binary Word files (`.doc`; save them as `.docx`), and scanned PDFs, which
need OCR. Each is rejected with a reason; nothing is dropped silently.

### Books and other long documents

A training stage cuts each record to its context length (`max_seq_len`), so a book kept
as one record would lose everything after its first page. `convert` therefore splits any
text longer than `--max-chars` characters (default 3000) into several records:

- A record ends at a blank line where it can, then at the end of a paragraph, then of a
  sentence. No text is dropped, repeated or reworded, and a heading stays with the text
  under it.
- The records of one document are of similar size, and each says where it came from
  (`part` 3 of `parts` 41 of `handbook.pdf`).
- Conversations are never split.

**Choosing the size:** about 3 characters for each token of the `max_seq_len` you will
train at. The default suits `max_seq_len: 1024`; for 512 use `--max-chars 1500`, for 4096
use `--max-chars 12000`. `convert` prints the size of the longest record, and `train`
tells you before it starts if a stage would still cut records.

```
python -m llmframework convert raw/books --license CC-BY-4.0 --out data --max-chars 6000
```

### What PDFs lose, and what is fixed

A PDF stores pages, not a text. Three things the page layout adds are undone:

- Running headers, footers and page numbers are removed: a line at the top or bottom of
  a page that repeats, page number aside, on the pages around it. A heading that comes
  once a chapter is kept.
- A word hyphenated at the end of a line is joined again.
- A page that ends in the middle of a sentence runs on into the next.

What is not fixed, because it cannot be done reliably from the text alone:

| In the PDF | In the records |
|---|---|
| Ordinary prose in one column | Reads well. Lines are as long as they were on the page |
| Two columns | The order of the text can be wrong |
| Tables | The cells, without their layout |
| Code | Usually without its indentation |
| Formulas, figures | Lost or garbled |
| Scanned pages | No text: a wholly scanned PDF is rejected as `needs_ocr` |

So books of prose convert well, and technical manuals with many tables or code listings
less so. `convert` names the files that look badly read, under "Check these files":

| Notice | Meaning |
|---|---|
| `pages_without_text` | A tenth of the pages or more have no text: scans or pictures |
| `little_text` | Under 200 characters a page: slides, or mostly pictures |
| `garbled_text` | Characters that could not be read: the PDF's fonts do not say what they are |
| `spaced_letters` | The text was read one letter at a time |

A file with a notice is still converted. Look at it, and leave it out if it is bad.

### Collections with a converter of their own

A file's type says how to read it, not what it is. Three collections need more than
that, and each has a converter, chosen with `--format` and adjusted with
`--set NAME=VALUE` (repeat it for more than one). Each is given as it was downloaded: the
archive itself, the folder it is in, or the folder it was unpacked into.

What an option leaves out is counted and printed under "Left out", by reason. It is not
an error: nothing is wrong with a closed question or a French book.

#### Stack Overflow and other Stack Exchange sites

The data dump of a site is one archive (`.7z`) holding `Posts.xml`, `Users.xml`,
`Votes.xml` and others. Only `Posts.xml` is read: it holds every question and answer, each
answer with its score and the question it belongs to. Give the archive as downloaded: the
file is read out of it as it is decompressed and never written to disk, which for Stack
Overflow saves about a hundred gigabytes. A folder the archive was unpacked into, or
`Posts.xml` itself, works as well.

Conversations, for an `sft` stage: each question (its title, then its body) with one
answer, the one the asker accepted or else the one with the highest score.

```
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --out data/answers
```

Preferences, for a `dpo` stage: the same question and answer, with a poorly voted answer
to the same question as the worse reply. Questions that have no such answer are left out.

```
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set records=preferences --out data/votes
```

| `--set` | Default | Means |
|---|---|---|
| `records=` | `conversations` | `conversations` or `preferences` |
| `min_score=` | `1` | The least score of the answer that is used. An accepted answer below it gives way to a better scored one |
| `tags=` | every question | Only questions with one of these tags: `tags=python,pandas` |
| `closed=` | `no` | `yes` also uses closed questions |
| `rejected_score=` | `0` | Preferences: the highest score the worse answer may have |
| `gap=` | `3` | Preferences: how far below the better answer's score it must be |
| `part=` | `all` | `training` or `held_out`: the questions divide into two parts that share none, so a model is judged on questions it was not trained on. Convert once with each, into two folders |
| `held_out_every=` | `100` | One question in this many is in the held-out part |

Good to know:

- Posts are HTML in the dump. They are written as plain text laid out like Markdown:
  code blocks keep every space and line and are fenced, with their language where the
  post names it; links keep their words and lose their addresses; pictures are left out.
- Each record says which posts it came from (`question 11227809, answer 11227902`).
  Their pages are `https://stackoverflow.com/q/<question>` and `/a/<answer>`, which is
  what the licence's attribution asks for.
- Posts are licensed CC BY-SA 4.0, 3.0 or 2.5, by the date they were written; the
  converter records the one licence you give for the whole dump.
- Stack Overflow's own dump is very large (tens of millions of posts). The file is read
  twice, a little at a time, and never held in memory; the conversion prints how far it
  is. From the archive each reading decompresses it again, which is slower than reading
  an unpacked `Posts.xml` but needs no room for one. It needs free disk space for its working file in the system's temporary folder: a
  few gigabytes for Stack Overflow itself. `tags` and a higher `min_score` are how
  to get a set of a size you can train on.
- **Check the terms you downloaded it under.** The content is Creative Commons, but
  Stack Overflow's download page currently asks you to confirm the file is for projects
  that do not include training a language model, and to contact them about that use. This
  tool cannot check that for you.

#### Project Gutenberg

The library is one file, `txt-files.tar`: one `.txt` file a book, in numbered folders.
Give that file, and it is read without being unpacked:

```
python -m llmframework convert raw/gutenberg/txt-files.tar --format gutenberg --license LicenseRef-public-domain --set language=en --out data/books
```

If `pg_catalog.csv` is in the same folder it is used for each book's title and language,
by the number in the file's name. The folder that holds the two (`raw/gutenberg`) can be
given instead, and so can a folder the texts were unpacked into.

Each book is written without what Project Gutenberg adds to its file: everything before
the `*** START OF THE PROJECT GUTENBERG EBOOK` line and from the `*** END OF` line on (the
licence), and the lines at either end that credit the transcribers or name Project
Gutenberg. Its paragraphs, typed with a line break every seventy characters, become
running text; verse and anything indented keep their lines.

| `--set` | Default | Means |
|---|---|---|
| `language=` | every book | Only books wholly in these languages, by the catalogue's code: `language=en` or `language=en,fr` |
| `min_chars=` | `500` | Shorter books are left out |
| `unwrap=` | `yes` | `no` keeps every line break as typed |
| `catalog=` | `pg_catalog.csv` beside `txt-files.tar`, or in the folder given | The catalogue file, when it is somewhere else |

A book with no START line is rejected (`no_gutenberg_markers`), and so is a book whose
header says it is copyrighted (`copyrighted`): Project Gutenberg hosts some works that
are still in copyright. The rest are in the public domain in the United States, which is
not every country: check the law where you are. `LicenseRef-public-domain` is a name of
your choosing, which the recipe must then allow in its `licenses`.

#### The documentation of Git repositories

Clone each repository into one folder, a folder for each. Only the documentation is
needed, so a sparse checkout of the folder that holds it is enough and much smaller:

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/postgres/postgres.git raw/source_docs/postgres
git -C raw/source_docs/postgres sparse-checkout set doc
git clone --depth 1 --filter=blob:none --sparse https://github.com/django/django.git raw/source_docs/django
git -C raw/source_docs/django sparse-checkout set docs
```

An archive of a repository (GitHub's "Download ZIP", or a release's `.tar.gz`) can be
given in place of a clone. Then one command converts them all:

```
python -m llmframework convert raw/source_docs --format docs --license LicenseRef-project-docs --out data/docs
```

Markdown (`.md`, `.markdown`), reStructuredText (`.rst`), DocBook SGML (`.sgml`) and
plain text (`.txt`) files are read, and nothing else: no source code. Markdown and
reStructuredText are kept exactly as written, blank lines and the indentation of code
included, because that is how a model will be asked to write them. SGML is written as
the page reads: tags dropped, paragraphs re-flowed, program listings kept as code.
Nothing under `.git` is read, and licence texts and build files (`LICENSE`,
`requirements.txt`, `CMakeLists.txt`) are left out. Each record's path starts with the
repository's folder (`postgres/doc/src/sgml/mvcc.sgml`).

| `--set` | Default | Means |
|---|---|---|
| `min_chars=` | `100` | Shorter files are left out: stubs and empty indexes |

Every project has its own licence. To record each, list the repositories in a
[sources file](#several-sources-with-different-licences-or-layouts), one entry for each
with its `license` and `"format": "docs"`. `fetch` writes that file for you:

#### The most-starred GitHub repositories

To use the documentation of many projects without choosing each, `fetch` downloads the
most-starred public repositories that match a search and records each one's licence:

```
python -m llmframework fetch github --top 200 --language python --license MIT,Apache-2.0,BSD-3-Clause
python -m llmframework convert --sources raw/github/sources.json
python -m llmframework convert --sources raw-held-out/github/sources.json
```

The first command asks GitHub's search for the repositories, most stars first, and
downloads the archive of each one's default branch into `raw/github/`. One in every ten
goes to `raw-held-out/github/` instead, so a model is judged on projects it was not
trained on. Each folder gets `sources.json`, which lists every archive with its
repository's licence, and `repositories.json`, which says what each archive is: its
repository, stars, branch, size and SHA-256. The other two commands convert the
documentation files in them into `data/github` and `eval/github`. Nothing is unpacked.

| Option | Default | Means |
|---|---|---|
| `--top N` | | How many repositories, most stars first. At most 1000: GitHub's search lists no more for one query |
| `--language NAME` | any | Only repositories mostly in this language |
| `--topic NAME` | any | Only repositories with this topic, such as `machine-learning` |
| `--min-stars N` | `1` | Only repositories with at least this many stars |
| `--license ID[,ID]` | any GitHub can name | Only repositories under one of these licences |
| `--max-mb N` | `500` | A larger repository is left out |
| `--held-out-every N` | `10` | One repository in this many is kept aside; `0` keeps none |
| `--list` | | Only list what would be downloaded, with each one's stars and licence |

Good to know:

- **Licences.** A repository GitHub cannot name a licence for is left out: nothing says
  its text may be used. Every other one is recorded under its own licence, and a recipe
  trains only on the licences its `data.licenses` lists, so that list is where you decide
  what you accept. The licence is the one GitHub detects for the repository; a project
  may license its documentation differently, which this does not see.
- **It is a download of whole repositories**, of which only the documentation is read:
  `--list` first shows what a search would bring. The size GitHub reports includes a
  repository's history, so an archive is usually much smaller than `--max-mb` assumes.
- **It can be continued.** Run the same command again after it was stopped, or after
  GitHub refused more requests for a while: what is already there is kept. Running it
  with a larger `--top` adds to what is there.
- **More than 1000**, or a mix: run it again with another `--language` or `--topic`.
- **No account is needed.** Without one GitHub allows ten searches a minute, which is
  enough. If the environment has a `GITHUB_TOKEN`, it is sent with the search, to GitHub
  only, and never written anywhere.
- It has been run against GitHub for a listing only. Downloads have been tried against a
  stand-in for GitHub, not the site itself.

### The four kinds of record

Whatever the input, what is written is one of four kinds of record, and each kind of
training stage reads one. In a `.jsonl` file of your own, a line of each kind looks like:

| Kind | Read by | A line |
|---|---|---|
| text | `pretrain` | `{"text": "Any text at all."}` |
| conversation | `sft` | `{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}` |
| preference | `dpo`, `reward_model` | `{"messages": [{"role": "user", "content": "Hi"}], "chosen": "Hello, how can I help?", "rejected": "What?"}` |
| feedback | `kto` | `{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}], "label": true}` |

A preference is a prompt with a better (`chosen`) and a worse (`rejected`) reply. Feedback
is a conversation whose last reply is marked wanted (`true`) or not. A record that states
half a preference is rejected, not read as a conversation.

If the text is in a field with another name, say which: `--map text=description`.

### Files written for another tool: `--format`

`--format` names what your files **already are**. It says how to read them; what is
written is always the four kinds above. Besides the three collections, it names the
layout of JSON files written for another training tool:

| `--format` | The file has |
|---|---|
| `alpaca` | `instruction`, `input`, `output`, and optionally `system` and `history` |
| `sharegpt` | `conversations`, a list of `{"from": ..., "value": ...}` |
| `openai` | `messages`, a list of `{"role": ..., "content": ...}` |

Each may also carry `chosen` and `rejected`, or `label`. A layout is never guessed.

```
python -m llmframework convert raw/chats.json --format sharegpt --license MIT --out data
```

### Several sources with different licences or layouts

Options on the command line apply to every path named. When sources differ, list them in
a JSON file, one entry for each, and give that file in place of the paths:

```json
[
  {"path": "wiki", "license": "CC-BY-SA-4.0"},
  {"path": "handbook.pdf", "license": "CC-BY-4.0"},
  {"path": "chats.json", "license": "MIT", "format": "sharegpt"},
  {"path": "tickets.csv", "license": "Apache-2.0", "mapping": {"text": "description"}},
  {"path": "gutenberg", "license": "LicenseRef-public-domain", "format": "gutenberg", "options": {"language": ["en"]}}
]
```

```
python -m llmframework convert --sources raw/sources.json --out data
```

| Field | Is | The same as |
|---|---|---|
| `path` | a file, a folder or an archive, relative to the JSON file or anywhere (`D:/library`) | a path on the command line |
| `license` | the licence of those files | `--license` |
| `format` | what the files already are: a layout or a collection | `--format` |
| `mapping` | where the content is, when its field has another name | `--map` |
| `options` | the options of a collection's converter | `--set` |

These are the fields of the list of sources, not of your data.

### From Python

```python
from pathlib import Path
from llmframework.ingest import Source, convert

report = convert(
    [
        Source(Path("raw/wiki"), license="CC-BY-SA-4.0"),  # a folder: every file under it
        Source(Path("raw/chats.json"), license="MIT", format="sharegpt"),
        Source(Path("raw/tickets.csv"), license="Apache-2.0", mapping={"text": "description"}),
        Source(Path("raw/gutenberg"), license="LicenseRef-public-domain", format="gutenberg", options={"language": ["en"]}),
    ],
    Path("data"),
    max_chars=3000,
)
print(report.manifest.id, report.records, report.rejections, report.notices, report.left_out)
```

Converting the same files again with the same options gives the same manifest id. The
output folder must be new: a conversion is never written over an earlier one.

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

The estimate and the benchmark are built on a transformer. For a MatMul-free model they
have not been checked against a measurement, so treat what they say as a rough guide.

## Recipes in detail

A recipe is a mapping, normally kept as YAML. The `recipe` command writes one
([Quick start](#2-write-the-recipe)); this section is what is in it, for changing one or
writing your own. [docs/SPEC.md](docs/SPEC.md) §3 lists every field; a misspelt field is an
error that names the closest valid one.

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

`recipe --moe N` writes both recipes below: with `--tokenizer`, a new MoE model; with
`--checkpoint`, a dense model converted to one. A `scratch` recipe builds an MoE model by
saying so in its blueprint, and a `base` recipe adapts an MoE checkpoint (Mixtral or
Qwen2-MoE style) like any other:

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

### MatMul-free models

A [MatMul-free language model](https://github.com/ridgerchu/matmulfreellm) (Zhu et al.,
2024) differs from the others in two ways. Every weight it computes with is one of three
values (-1, 0 or 1, times one scale for the layer), and the numbers passed into each layer
are rounded to 8 bits, so on hardware built for it a layer needs additions where other
models need multiplications. And it has no attention: a recurrent unit carries what the
model has read from one token to the next.

`recipe --matmulfree` writes the recipe for a new one; in the file it is the blueprint's
family:

```yaml
init:
  mode: scratch
  schedule: {warmup_steps: 500, peak_lr: 4.0e-3, decay: cosine}
  blueprint:
    family: matmulfree
    vocab_size: 32000
    d_model: 512
    n_layers: 8
    n_heads: 1                       # the model has no attention, so nothing uses this
    max_seq_len: 1024
```

The models its authors released (`ridger/MMfreeLM-370M`, `-1.3B` and `-2.7B`) are adapted
with a `base` recipe like any other checkpoint: download one into a folder and give it to
`recipe --checkpoint`. A model trained here is saved in the same format as theirs.

What is different about training one:

- **`full` at every stage.** While it is trained the model keeps every weight in full
  precision and rounds it each time it is used. A LoRA adapter would bypass that rounding,
  so `lora` and `qlora` are refused.
- **`pretrain` and `sft` only.** `dpo`, `kto` and `reward_model` run on LLaMA-Factory,
  which cannot load this model.
- **A much higher learning rate.** A step too small to move a weight past a rounding
  point changes nothing. `recipe` writes `4.0e-3` for a new model, which is what its
  authors used for their smallest (they used `2.5e-3` and `1.5e-3` for the larger two).
  They did not publish settings for adapting a trained model: the `4.0e-4` that `recipe`
  writes for that is this project's starting point, not a tested value.
- **No saving while training.** Memory and time are about those of a transformer of the
  same size, because the full-precision weights are what is trained. The saving the design
  is made for comes when the finished model runs on software or hardware built for
  ternary weights, which this project does not provide: a model is exported in full
  precision.

**Two pieces of code can train it**, and they compute the same model from the same
checkpoint. This project's own needs PyTorch alone, so it runs on a CPU and on any GPU
PyTorch can use. The package of the model's authors (`mmfreelm`) has GPU kernels that are
faster, and that its authors report also need less memory; it runs only on a CUDA GPU
that Triton supports ([Install](#install) says which). A stage's `matmulfree_kernels`
parameter chooses:

| `matmulfree_kernels` | What trains the model |
|---|---|
| `auto` (the default) | `mmfreelm`, if it is installed, the run is on a CUDA GPU and a trial step with it works; otherwise this project's code |
| `llmframework` | This project's code, always |
| `mmfreelm` | `mmfreelm`, and the stage is refused if it cannot be used |

The run's rendered configuration (`<stage>.reference.json`) says which one trained the
model, and if it was not `mmfreelm`, why. To see what a machine can use before training,
and how the two compare on it:

```
python scripts/matmulfree_check.py
```

With the container image from [Install](#install):

```
docker run --rm --gpus all --entrypoint python llmframework /opt/llmframework/scripts/matmulfree_check.py
```

It says which code would train a model here and why, trains a throwaway model of its own
with each that works, compares what the two compute for the same weights, and times them.
With `--checkpoint DIR` it also loads a released model from that folder. It downloads
nothing and prints a JSON report.

### Ternary experts

A way to take the best of two designs. A mixture of experts gives a model more capacity
without more work a token, but every expert is a full set of weights to hold in memory.
Ternary weights (-1, 0 or 1, times one scale for the matrix) take two bits each where
ordinary ones take sixteen. So the experts are made ternary, and nothing else is:

- **The model you start from keeps everything**, in full precision: its attention, its
  norms, its embeddings, and each layer's MLP, which every token still goes through.
- **Each layer gains a router and N experts** of its MLP's shape, with ternary weights
  and 8-bit inputs. A token goes to the one expert its router scores highest (or the
  `top_k` highest), and what that expert computes is added to the MLP's output.

This is the layer of [MoTE](https://arxiv.org/abs/2506.14435) (Wang et al., 2025), built
here from the paper's equations. It is not a MatMul-free model: attention and the model's
own MLPs multiply as they always did.

`recipe --ternary-experts 4` writes the recipe ([walkthrough 10](docs/WALKTHROUGHS.md#10-add-ternary-experts-to-a-model)).
In the file it is a transform and a stage setting:

```yaml
init:
  mode: base
  checkpoint: my-org/base-model
  seed: 1
  transforms:
    - {kind: ternary_experts, experts: 4, top_k: 1, init: copy, acknowledge: architecture-change}
abort: {loss_spike_factor: 3.0, on_nan: rollback, min_router_entropy: 0.5}
stages:
  - name: sft
    kind: sft
    method: full
    params: {learning_rate: 1.0e-4, trainable: experts}
```

| Setting | Values | What it does |
|---|---|---|
| `experts` | 2 or more | Experts added to each layer that gets them. The paper uses 4 |
| `layers` | absent (every layer), or a list such as `[25, 26, 27]` | The layers that get experts, numbered from 0. Fewer layers need less memory to train: see [an 11 GB GPU](#ternary-experts-on-an-11-gb-gpu). `recipe --expert-layers last:3` writes it |
| `top_k` | 1 (default) to `experts` | Experts a token is sent to. The paper uses 1: with the model's own MLP that is two MLPs a token |
| `init` | `copy` (default), `zero` | How the experts start. `copy`: each is a ternary copy of its layer's MLP, as in the paper; the model is then no longer exactly the one you gave it, and training has to settle it. `zero`: the same, with each expert's output silenced, so the model starts as exactly the one you gave it; this is checked before training. The paper did not try `zero` |
| `router_aux_loss_coef` | 0.01 (default) | The weight of the loss term that keeps the experts evenly used |
| `trainable` (a stage's `params`) | `all` (default), `experts` | `experts` trains the routers and experts and freezes everything the model had, as the paper does. `recipe` writes it |
| `autocast` (a stage's `params`) | `off` (default), `bf16` | `bf16`: a training step computes in 16 bits where that is safe, which halves the memory of what it holds while it computes. The weights, their gradients and the optimizer stay in 32 bits. For any model the reference backend trains |

What to know:

- **Which models.** A dense model whose layers have a gated MLP (`gate_proj`, `up_proj`,
  `down_proj`): Llama, Mistral, Ministral, Qwen2 and Qwen3, Gemma (1 to 3), OLMo (1 to 3),
  SmolLM3, Granite, Helium, StableLM, Cohere, EXAONE 4, Doge and Hunyuan. Each has been
  tried here on a small model with random weights; any other is refused by name.
- **The result is a mixture of experts**, so the recipe needs `min_router_entropy`, the
  run reports how the routers spread the tokens, and a gate can hold `router_entropy`.
- **`full` only**, on text and conversations, on the reference backend. LoRA and QLoRA
  are refused, and `dpo`, `kto` and `reward_model` are not available for it.
- **Precision.** Weights that are trained are held in 32 bits: an expert's three values
  are rounded from what training adds up, and a step is too small to survive in 16. The
  experts and routers always are; the model's own weights stay in the precision their
  checkpoint stores (usually 16 bits) while they are frozen, and are widened to 32 when
  they are trained too (`trainable: all`, and `full` on any model).
- **Memory to train.** 16 bytes for every weight of every expert (the weight, its
  gradient and two values of the optimizer), on top of the model itself: four experts in
  every layer of a 3B model are about 160 GB.
  [Walkthrough 10](docs/WALKTHROUGHS.md#10-add-ternary-experts-to-a-model) has the
  figures for three sizes of one model. Giving experts to some layers only (`layers`)
  is what brings that within reach of one GPU: see
  [an 11 GB GPU](#ternary-experts-on-an-11-gb-gpu).
- **How the routers start.** A new router's weights are random, and most of what it
  reads is the same for every token, so left alone it would send nearly everything to one
  expert and the run would stop at its first steps. When training starts, each router is
  made to ignore what the tokens of the first four batches share.
- **The learning rate** `recipe` writes, `1.0e-4`, is the one reported for the paper's
  experts. It has not been tuned here.
- **Evidence.** The paper's results are on models that read images as well as text, at
  0.5B to 3B parameters, and it found the gain over full-precision experts only from
  about 1.5B up. For a text-only model this is an experiment.

**Packing.** While it is trained, an expert is held in full precision, because that is
what training changes: a model with experts is larger in training than the one you
started from. The saving comes when the finished model is packed:

```
python -m llmframework pack runs/my-model-with-experts/01-sft/export --out packed/my-model-with-experts
```

| | Bits a weight | Four experts, as a multiple of the layer's own MLP at 16 bits |
|---|---|---|
| As trained by the reference backend | 32 | 8 |
| Full-precision experts, as an ordinary MoE stores them | 16 | 4 |
| Packed | 2 | 0.5 |

So a packed model with four experts a layer holds its own MLPs and half as much again,
where a full-precision mixture of four experts holds four times its MLPs. That is the
arithmetic behind the paper's 6.8 GB against 18.1 GB of expert memory at 3B. `pack`
prints what your model's weights take before and after. Everything else is kept in the
precision it is in: 16 bits if the model's own weights were frozen and its checkpoint
stored them so, 32 if they were trained. `--precision float16` (or `bfloat16`) stores it
in 16 bits whatever it was.

A packed model computes what the trained model computed: the two bits are the values the
expert was already computing with. It rebuilds each expert's matrix when the expert is
used and lets it go again, so what stays in memory is the packed form; that costs some
time each step, which `scripts/ternary_experts_check.py` measures. It cannot be trained
further, so keep the model it was packed from.

A model with experts, packed or not, is in this project's own format: it is loaded by
this project's code, not by `transformers` alone.

#### Upcycling without training

`upcycle` writes a model as one with ternary experts straight from its checkpoint: no
data, no training, no GPU. The model is read one weight at a time and written a 2 GB
file at a time, so it needs the memory of one such file, not of the model.

```
python -m llmframework upcycle checkpoints/Qwen2.5-Coder-1.5B --experts 4 --pack --out checkpoints/Qwen2.5-Coder-1.5B-experts-packed
python -m llmframework upcycle checkpoints/Qwen2.5-Coder-1.5B --experts 2 --layers last:3 --out checkpoints/Qwen2.5-Coder-1.5B-experts
```

The first writes a packed model, for running. The second writes one whose experts can
be trained: give it to `recipe` as the `--checkpoint`, with no `--ternary-experts`
(it has them), and write `trainable: experts` in each stage's `params`.

| Option | Default | Means |
|---|---|---|
| `--experts N` | | Experts for each layer that gets them: 2 or more |
| `--layers LAYERS` | `all` | Which layers: `all`, `last:N`, `first:N`, or numbers and ranges such as `0,4,8` or `20-27` |
| `--init` | `zero` | `zero`: the model computes exactly what it did. `copy`: each expert is a ternary copy of its layer's MLP, as the paper starts them |
| `--top-k K` | `1` | Experts a token is sent to |
| `--seed N` | `1` | What the routers' starting weights are drawn from |
| `--pack` | | Store the experts as two bits a weight: small, for running, and not trainable |
| `--precision` | as the model has it | With `--pack`: store everything else in this precision |

What to know:

- **The experts are untrained.** Upcycling changes what the model is made of, not what
  it knows. With `--init zero` the experts add nothing yet, so the result answers as
  the model you gave it does; with `--init copy` it answers worse until it is trained.
  What the experts are for is only learned from data, by `train`.
- **It writes what a run would start from.** With the same options and seed, the result
  holds exactly the weights `recipe --ternary-experts` and `train` begin with, so
  training it later is the same as doing both in one run. Its routers are started on
  the data when its first stage begins, as a run's are.
- **Size.** Unpacked, an expert is 32 bits a weight: four experts in every layer of
  Qwen2.5-Coder-1.5B are about 18.5 GB on disk, beside the model's 3.1 GB. Packed they
  are about 1.2 GB. `--layers` reduces both in proportion.

#### Trying a model in the terminal

`generate` loads a model and continues what you type, printing the text as it is
written. It loads any model this project can: an ordinary checkpoint, one with experts,
a packed one.

```
python -m llmframework generate checkpoints/Qwen2.5-Coder-1.5B-experts-packed
python -m llmframework generate checkpoints/Qwen2.5-Coder-1.5B-experts-packed --prompt "def fibonacci(n):" --max-new-tokens 100
```

The first asks for prompts until an empty line; the second writes one continuation and
ends. In a container the first needs `-it`, so that you can type:
`docker run --rm -it --gpus all -v ${PWD}:/work llmframework generate checkpoints/Qwen2.5-Coder-1.5B-experts-packed`.

| Option | Default | Means |
|---|---|---|
| `--prompt TEXT` | asks for prompts | The text to continue |
| `--max-new-tokens N` | `200` | How much to write |
| `--temperature T` | `0` | `0`: always the likeliest token, so the same text every time. Above 0: sampled |
| `--device` | `auto` | `auto` uses a GPU if PyTorch can use one; `cpu` runs without |
| `--precision` | as stored | `float32`, `float16` or `bfloat16`. Without it a model stored in 16 bits runs in 32 on a CPU, and on a GPU that has no `bfloat16` arithmetic of its own |

- **It uses the GPU when there is one**, and says where the model was loaded and in what
  precision. In a container that needs `--gpus all`.
- **The prompt is continued as plain text.** No chat template is applied, which is right
  for a base model such as Qwen2.5-Coder: give it the start of what you want written.
- **A packed model is slower a token** than its size suggests: each expert's matrix is
  rebuilt from its two bits whenever it is used.
- It has been run on a CPU with small models; not yet on a GPU.

#### Ternary experts on an 11 GB GPU

Training holds 16 bytes for every expert weight, so what fits is decided by how many
experts there are and how many layers have them. For Qwen2.5-Coder, one expert in one
layer costs:

| Model | One expert in one layer | The model itself (16 bits, frozen) | Fits in about 8 GB, leaving room for a step |
|---|---|---|---|
| `Qwen2.5-Coder-0.5B` (24 layers) | 0.21 GB | 1.0 GB | 4 experts in 8 layers (7.7 GB), or 2 in 12 (6.0 GB) |
| `Qwen2.5-Coder-1.5B` (28 layers) | 0.66 GB | 3.1 GB | 2 experts in 3 layers (7.1 GB) |
| `Qwen2.5-Coder-3B` (36 layers) | 1.08 GB | 6.2 GB | 2 experts in 1 layer (8.4 GB): too tight to recommend |

For the 1.5B model:

```
python -m llmframework recipe --data data/answers --eval eval/answers --checkpoint Qwen/Qwen2.5-Coder-1.5B=checkpoints/Qwen2.5-Coder-1.5B --ternary-experts 2 --expert-layers last:3 --batch-size 1 --max-seq-len 512 --name qwen-coder-1.5b-experts
```

and then add `autocast: bf16` to the stage's `params` in the file it writes, which
halves what a step holds while it computes.

- **These figures are arithmetic** from the models' published sizes, and none of these
  runs has been made. What a step itself holds comes on top and depends on the batch and
  the context length, which is why the example sets both low. If training stops with an
  out-of-memory error, use fewer layers first.
- **Why the last layers.** With the model's own weights frozen, a step only has to work
  backwards as far as the first layer that has experts, so experts in the last layers
  cost the least to train. Whether the last layers are also where experts help most has
  not been measured here; the paper gives them to every layer.
- **A packed model always fits.** Running needs no gradients: all four experts in every
  layer of the 1.5B model are 4.2 GB packed.

```python
from llmframework.backends import ternary_experts

model = ternary_experts.load_model("packed/my-model-with-experts")
written = model.base.generate(input_ids, max_new_tokens=50)   # model.base is an ordinary transformers model
```

To see what this costs on a machine before training anything:

```
python scripts/ternary_experts_check.py
```

With the container image from [Install](#install):

```
docker run --rm --gpus all --entrypoint python llmframework /opt/llmframework/scripts/ternary_experts_check.py
```

It adds experts to a model of its own with random weights, trains the experts alone and
then everything (time and peak GPU memory of each), packs the result, and reports what
the weights take in memory and how closely the packed model agrees with the trained one.
`--base-precision bfloat16` makes the model one stored in 16 bits, as released models
are, and `--autocast` trains with `autocast: bf16`.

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

It checks the installation, not your model: it makes a throwaway test model of its own
(random weights, a few layers), trains it through the backend with LoRA, full training,
LoRA in bf16 and QLoRA, resumes a run from the engine's checkpoint, restarts one as a rollback
would, stops one part-way, and trains DPO, KTO and reward-model stages. A case that fails
is reported and the check goes on (`--only dpo,kto` runs some of them); it downloads
nothing and prints a JSON report. With the container image from [Install](#install):

```
docker run --rm --gpus all --entrypoint python llmframework /opt/llmframework/scripts/llamafactory_check.py
```

If training fails with "Failed to find C compiler": on a GPU, PyTorch compiles some
kernels on first use. The backend switches that off, and the report says under
`kernels_compiled_at_run_time` whether that was enough on your PyTorch; if it was not,
install a C compiler (the container image has one). If it fails with
"stdlib.h: No such file or directory", the compiler is there but the C library's headers
are not: on Debian or Ubuntu, `apt install libc6-dev` (the image has them too; an image
built before they were added needs `docker build` again).

## Checking a GPU

The benchmark's memory measurement and the reference backend's GPU path can be checked on
any machine with a CUDA GPU:

```
python scripts/gpu_check.py
```

It measures shallow copies of a model, extrapolates to the full depth, then measures the
full depth to see how close the extrapolation was; and it trains, repeats and resumes a
throwaway test model of its own on the GPU. Neither says anything about the size of the
model you will train: that is set by your recipe, your data and the method. It downloads
nothing and prints a JSON report. When PyTorch cannot be loaded or cannot use the GPU, it
says why and stops.

### If it does not run

| What you see | Cause | What to do |
|---|---|---|
| `convert` ends with "the shards are written, but one could not be read back", often after "Invalid argument" (Windows) | Something stopped the tool reading a file it had just written. On Windows that is usually antivirus: text from the web, such as a Stack Overflow dump, can hold what a scanner takes for malware, and the scanner blocks or removes the shard | Look in Windows Security under Protection history. If a shard was blocked or removed, allow or restore it there, and consider excluding your project's `data` and `eval` folders from scanning: they hold text, not programs, but an excluded folder is not checked at all, so that is your decision. Then run the same `convert` command with `--finish`: it writes the manifest from the shards that are there, and converts nothing again |
| In a container: "invalid choice" for a command, or "unrecognized arguments" for an option, that this page describes | The image was built before that command or option was added: it holds the code it was built from | Build the image again, or add `-e PYTHONPATH=/work/src` to the `docker run` command so that it uses the code in your project folder |
| "this command needs the Python package '...', which is not installed in this Python" | Only `convert` and `fetch` run without the libraries: `describe`, `recipe`, `train` and `pack` need them, and this Python does not have them | Run `python install.py`, or run the command in the container image: `docker run --rm --gpus all -v ${PWD}:/work llmframework COMMAND ...` |
| "This Python installs packages into a folder whose path is too long for Windows", or `pip` fails with a path-length `OSError` | The Microsoft Store Python installs into a very long path, and PyTorch's files do not fit in the 260 characters Windows allows | Install into an environment in a short path, which one command makes: `python install.py --venv C:\llmvenv` (with `--older-gpu` if you use it), then run commands as `C:\llmvenv\Scripts\python -m llmframework ...` |
| "PyTorch is a CPU-only build" | On Windows `pip install torch` installs the CPU build | Install again, naming a CUDA build: `python install.py --torch "..."` with what [pytorch.org](https://pytorch.org/get-started/locally/) gives for your card (`torch`, `torchvision` and `torchaudio` together) |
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
on your own machine:

```
python install.py --older-gpu
```

It installs `torch==2.14.1 torchvision torchaudio` from
`https://download.pytorch.org/whl/cu126` before the project. `2.14.1` was the newest build
for CUDA 12.6 when this was written, and it runs on a GTX 1080 Ti; the versions on offer are listed at <https://download.pytorch.org/whl/cu126/torch/>.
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
    out_dir=Path("runs/base-model-tuned"),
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
