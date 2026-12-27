# llmframework — specification

**Version 0.18.** Everything described here is implemented and tested unless it says
otherwise. Not implemented: backends other than the reference and LLaMA-Factory backends
(§12), the `depth_upscale` transform, and a command for estimating (§2.1).

The README is where to start: it shows how to install, convert data, write a recipe and
train, and which stages and methods to choose; `WALKTHROUGHS.md` has a complete example
for each way of training. This document is the rules.

## What changed from v0.17

1. **Experts beside some layers only** (§3.5, `X1`): a `ternary_experts` transform may
   name the `layers` that get experts; `recipe --expert-layers` writes it.
2. **An `upcycle` command** (§2.1, `X7`) writes a dense checkpoint as a model with
   ternary experts without training it, a weight at a time.
3. **A missing library** is reported by name with how to install it, not as a traceback
   (§2.1).
4. **A `generate` command** (§2.1) loads a model and writes text with it in the terminal.
5. **A conversion that stops at its manifest** is finished from its shards (§5, `I22`).

## What changed from v0.16

1. **Fixed folders** (§2.2, `H1`–`H2`): raw data is in `raw/` and `raw-held-out/`,
   converted data in `data/` and `eval/`; `convert` without `--out` writes to the folder
   that belongs to what it was given.
2. **A `fetch` command** (§2.2, `H3`–`H7`) downloads the most-starred GitHub
   repositories that match a search into the raw folders, with each one's licence.

## What changed from v0.15

1. **Ternary experts** (§3.5, `X1`–`X5`): a `ternary_experts` transform gives every layer
   of a dense checkpoint a router and experts with ternary weights beside its own MLP,
   which stays as it is. A stage's `trainable: experts` trains the routers and experts
   alone. `recipe --ternary-experts N` writes the recipe.
2. **A `pack` command** (§2.1, `X6`) writes a model with ternary experts for running,
   each expert weight stored as two bits.
3. A recipe has at most one transform that makes a mixture of experts
   (`conflicting_transforms`).
4. **Released checkpoints as they are.** A checkpoint may have room for more tokens than
   its tokenizer uses (`P3`); files in a folder whose name starts with a dot are not
   part of a local checkpoint's revision; a model card's `license: other` with a
   `license_name` is `LicenseRef-<name>` (§12.1).
5. **Precision of training** (§12.1): the reference backend trains weights in 32 bits
   whatever the checkpoint stores, leaves frozen ones as stored, and has an `autocast`
   stage parameter.

## What changed from v0.14

1. **MatMul-free models** (§3.4, `Q1`–`Q5`) are a third family beside `dense` and `moe`:
   ternary weights, 8-bit layer inputs and a recurrent unit in place of attention. The
   reference backend builds one from a blueprint and adapts a checkpoint of one, with
   `full` training, in the checkpoint format of the models their authors released.
2. **Two implementations** (`Q4`): this project's own, in plain PyTorch, runs anywhere;
   the authors' package (`mmfreelm`) is installed by `install.py` where it can run and is
   used where its GPU kernels work. A stage's `matmulfree_kernels` parameter chooses.
3. **`recipe --matmulfree`** (`Q5`) writes the recipe for a new one.

## What changed from v0.13

1. **A source may be an archive** (§5, `I21`): `.zip`, `.tar` (plain or compressed) and
   `.7z` are read as the folder they pack would be, for ordinary documents and for the
   three collections. A Stack Exchange dump and the Project Gutenberg texts are converted
   as they are downloaded.
2. **A `recipe` command** (§2.1, `W1`–`W4`) and **`install.py`** (§2.1, `W5`), which v0.13
   introduced, are unchanged; `install.py` now also says whether the 7-Zip program was found.

## What changed from v0.12

1. **Collections with a converter of their own** (§5, `I18`–`I20`): a Stack Exchange data
   dump becomes conversations or preferences, Project Gutenberg texts become the books
   without the notices around them, and the documentation files of Git repositories
   become text. Chosen with `--format`, adjusted with `--set` (§2.1).
2. **Left out is not rejected** (§5, `I1`): what a collection's options pass over is
   counted by reason. reStructuredText and DocBook SGML are read; a folder whose name
   begins with a dot is not.
3. **A `recipe` command** (§2.1, `W1`–`W4`) writes the recipe for the data and the model
   at hand, so that no id is copied by hand.
4. **`install.py`** (§2.1, `W5`) installs everything a command needs and checks it; the
   container image is built by the same script.

## What changed from v0.11

1. **Long documents are split** (§5, `I15`): a text record longer than a limit becomes
   several, so a book is trained on whole and not cut to a stage's context.
2. **PDF text is cleaned** (§5, `I16`) of running headers, footers, page numbers and
   line-end hyphenation, and files that read badly are named (`I17`).

## What changed from v0.10

1. **`moe_upcycle`** (§3.1, `P19`, §12.1): the reference backend converts a dense Llama or
   Mistral checkpoint into a mixture of experts and checks that the result computes what
   the dense model did before training it.
2. **A command line** (§2.1): `convert`, `describe` and `train`, and a container image
   that holds them.

Words in capitals (MUST, MUST NOT, SHOULD) are requirements. Every requirement that a
machine can check has an ID such as `M3`; the test that enforces it cites the same ID.

## What changed from v0.9

1. **Mixture-of-experts models** (§9 `S6`, §12.1): the reference backend builds one from a
   blueprint, adapts an MoE checkpoint, and reports the router's expert load at every
   step. No MoE model is trained without a router guardrail or without that report.
2. **Data per stage** (§7, `D7`): a stage may pin its own manifest, so one recipe can
   train on conversations and then on preferences.
3. **A stage may say where it starts** (§10.4, `C7`): from an earlier stage or from the
   recipe's init. A reward model is now a branch of a recipe, not its end (`B17`).

## What changed from v0.8

1. **Preference and feedback records** (§5, `I13`–`I14`): a prompt with a better and a
   worse reply, and a conversation whose last reply is marked wanted or unwanted. JSON and
   JSONL in the Alpaca, ShareGPT and OpenAI layouts are read by naming the layout.
2. **Stage kinds `dpo`, `kto` and `reward_model`** (§12.2, `B16`–`B17`), run by the
   LLaMA-Factory backend. PPO is not available: see §12.2.
3. LLaMA-Factory and `bitsandbytes` are dependencies of the project (§12.2).
4. `B11` also covers kernels that PyTorch compiles at run time.

## What changed from v0.7

1. **LLaMA-Factory backend** (§12.2, `B12`–`B15`): an existing training engine, run as a
   separate program, under the same core. It adds QLoRA and real-size models, and through
   pass-through settings the engine's other methods. LLaMA-Factory is a dependency of the
   project, installed with it.
2. **`BackendError`** (code `engine_failed`): an engine that fails, or does something the
   core cannot work with, is an error that carries the engine's own output.

## What changed from v0.6

The benchmark and the reference backend were run on a GPU for the first time (§4.5,
"Checked on a GPU"). What that showed:

1. **Embeddings cost no compute** (`E19`). An input embedding table was being charged
   FLOPs like any other parameters.
2. **Time that does not depend on depth is measured, not scaled** (`E20`). The output
   layer and the loss were being charged as if they were extra layers.
3. **Allocator overhead is an amount, not a share** (`E11`). It was applied as a
   percentage of the whole model and over-stated memory by up to half.
4. **Timing noise widens the range both ways** (`E12`), not only upwards.
5. **An unusable GPU is refused with the reason** (`B10`): a driver older than the PyTorch
   build, or a card the build has no code for.
6. **No code is fetched at run time** (`B11`): `transformers` would otherwise download
   compiled kernels from the Hugging Face Hub when a loaded model runs on a GPU.

## What changed from v0.5

1. **Run loop** (§12, `B1`–`B8`): the core drives a backend through one stage, and owns
   preflight, guardrails, rollback, budget, resume and promotion.
2. **Run record** (§8, `A1`–`A3`): append-only and hash-chained.
3. **Reference backend** (§12.1): trains a tiny model on a CPU, from scratch or with LoRA
   on a checkpoint.
4. **`pretrain`** is a stage kind, so a from-scratch recipe no longer calls its first
   stage `sft`.
5. **Stage chaining** (`B9`): `run_recipe` runs every stage in order, each from the
   checkpoint the one before it promoted and exported.

## What changed from v0.4

The open decisions are settled (§13), and five gaps found during implementation are closed:

1. **Strict recipes** (`P17`, `P18`): unknown and unimplemented fields are rejected.
2. **Stage checks in every recipe** (`C5`): guardrail inheritance, required exit gates.
3. **Licence identifiers** (`M7`): SPDX ids, `LicenseRef-*` or `UNKNOWN`.
4. **Token census** (§4.1, `T1`–`T4`).
5. **Budget** (`E18`, `S5`): a warning at recommendation time and a hard stop at run time.

## What changed from v0.3

1. **Calibration benchmark** (§4.5, new, `E10`–`E17`): a short benchmark on the user's own
   device replaces the estimator's heuristics with measurements.

## What changed from v0.2

1. **More raw formats** (§5): XML, DOCX, CSV, TSV, XLSX and XLS, with `I9`–`I12`. Legacy
   `.doc` is rejected, not read.
2. **Record ids** are defined (§5).
3. **Only a positive reward needs verification** (`R1`); zero and negative rewards pass.
4. **The rollback count is for the whole run** (`S3`); it never resets.
5. **PDF extractor**: `pypdf`, as an optional dependency (§13).

## What changed from v0.1

1. **Sizing and resource estimation** (§4, new): the tool picks a model size from the data
   and hardware available, and reports VRAM and GPU-hours before anything runs.
2. **Raw-data ingestion** (§5, new): PDF, HTML, JSON and plain text become pinned shards.
3. **Initialization made precise** (§3): still exactly two modes. Architecture changes to a
   base checkpoint (MoE upcycling, depth up-scaling) are *transforms*: gated, ordered, and
   each one changes the architecture hash.
4. **Fail-closed promotion** (§11): a missing metric, a NaN, or an evaluation made with a
   different judge blocks promotion instead of passing silently.
5. **Rollback must change something** (§9): replaying a deterministic run reproduces the
   same loss spike, so a rollback that changes nothing is an infinite loop.
6. **Backends** (§12): `open-instruct` added for post-training, and a small reference
   adapter that runs on a CPU so the whole pipeline is testable in CI.
7. **Open decisions** (§13) are listed instead of being guessed.

## 1. Purpose

A model-agnostic, provenance-first tool for producing language models. A **recipe** is a
complete, pinned description of how one model is made. The tool turns raw data into
verified shards, tells the user what the recipe will cost, refuses to start when the
recipe and the world disagree, trains through a swappable backend, and promotes a
checkpoint only when it passes its gates.

Non-goals: writing a new training engine; hosting models; replacing evaluation harnesses.

## 2. Pipeline

```
raw files ─ingest→ shards + manifest ─size/estimate→ recipe ─preflight→ train (backend)
                                                                  │  ▲ rollback
                                                          stages ─┴──┘
                                                                  └─evaluate→ promotion gate → next stage / release
```

Every arrow consumes pinned inputs and produces a hashed output. A run is fully described
by `(recipe hash, manifest id, backend name + version, hardware profile)`.

### 2.1 Command line

`python install.py [--older-gpu | --torch SPEC] [--check] [--no-mmfreelm]`, from a clone, installs the
project and everything its commands need into the Python that runs it.

- `W5` After installing it MUST check each part a command needs (the project, PyTorch,
  `transformers`, PEFT, `tokenizers`, LLaMA-Factory, PyYAML, and the readers for PDF and
  Excel files) in a new process, say whether PyTorch can use a GPU and what to do if
  not, and exit with 0 only if nothing is missing. `--check` does only that. The
  container image is built by running the same script, so a build that lacks a part
  fails.

`llmframework <command>`, or `python -m llmframework <command>`. Exit status: 0 done, 1
nothing was produced, 2 it could not be done (the reason is printed with its code). A
library the command needs that is not installed is such a reason (`backend_unavailable`):
it is named, with how to install it, and no traceback is printed.

- `convert PATH... [--out DIR] [--license ID] [--format NAME] [--set NAME=VALUE]... [--map NAME=FIELD]... [--max-chars N] [--root DIR] [--json] [--finish]`:
  §5 for the files and folders named, into `DIR` (default: `H2`). Prints what was converted, the manifest
  id, every shard, every rejection, how many long documents were split (`I15`), the
  length of the longest text record, every notice (`I17`), and what was left out, by
  reason (`I1`). A path is a file, a folder or an archive (`I21`), anywhere on the machine.
  `--format` names what the files already are: a layout (`I13`) or a
  collection (`I18`–`I20`), whose options `--set` gives. A conversion of a collection
  prints how far it is, to standard error. `--sources FILE` reads a JSON list of sources
  (`path`, `license`, `format`, `mapping`, `options`) for inputs that differ; its paths
  are relative to the file. The raw files are never changed, and a folder that already holds shards is
  never written over.
- `fetch github --top N [--language NAME] [--topic NAME] [--min-stars N] [--license ID[,ID]]... [--max-mb N] [--held-out-every N] [--list]`:
  downloads raw data into the raw folders (§2.2).
- `recipe --data DIR... (--checkpoint [NAME=]DIR | --tokenizer FILE) [--eval DIR...] [--name NAME] [--method lora|qlora|full] [--max-seq-len N] [--batch-size N] [--max-gpu-hours H] [--moe EXPERTS] [--ternary-experts EXPERTS] [--expert-layers LAYERS] [--matmulfree] [--d-model N] [--n-layers N] [--n-heads N] [--out FILE]`:
  writes a recipe (YAML, or JSON if `FILE` ends in `.json`; default `recipe.yaml`) and
  prints its stages and the `train` command for it.
  - `W1` There is one stage for each `--data` folder, by the kind of its records: text
    `pretrain`, conversations `sft`, preferences `dpo`, feedback `kto`. Stages are in
    that order whatever order the folders are named in; folders of one kind keep theirs.
    A stage is named after its kind, and after its folder too where two share a kind. A
    folder that mixes kinds, holds nothing trainable, or repeats another is refused.
  - `W2` Nothing a recipe pins is typed: the manifest id of each folder, the
    checkpoint's revision and tokenizer hash (or the tokenizer's hash and vocabulary
    size), and `data.licenses`, which is the licences of the data and of the model.
  - `W3` `--checkpoint` gives `mode: base`, `--tokenizer` `mode: scratch` with a
    blueprint of `--d-model`, `--n-layers` and `--n-heads`; exactly one is given. `--moe`
    makes a new model a mixture of experts and adds `moe_upcycle` to a checkpoint, with
    `min_router_entropy` and a `router_entropy` gate. The first stage of a new or
    converted model is `full`; every other stage uses `--method`. `max_seq_len` is 1024,
    or what the checkpoint can read if that is less; more than it can read is refused.
    A `dpo` or `kto` stage has half the batch size, and `dpo` an `eval_accuracy` gate.
  - `W4` The recipe is checked as §3 before it is written, the file reads back as the
    same recipe, and an existing file is never written over.
- `describe PATH [--name NAME]`: the values a recipe pins for a checkpoint directory
  (revision, tokenizer hash, architecture hash) or for a `tokenizer.json` (hash and
  vocabulary size), printed as the recipe's `init` block.
- `upcycle MODEL --experts N --out DIR [--layers LAYERS] [--top-k K] [--init zero|copy] [--seed N] [--pack] [--precision float32|float16|bfloat16]`:
  writes a dense model as one with ternary experts, without training it (`X7`). `DIR`
  must be new or empty.
- `generate MODEL [--prompt TEXT] [--max-new-tokens N] [--temperature T] [--device auto|cpu|cuda] [--precision float32|float16|bfloat16]`:
  loads a model (any the reference backend loads, a packed one included) and prints the
  continuation of the prompt as it is written; without `--prompt`, of each line typed
  until an empty one. The prompt is plain text: no chat template is applied. With a
  temperature of 0 (the default) the likeliest token is always taken. It says which
  device and precision the model runs in; a model stored in 16 bits runs in 32 where the
  hardware has no arithmetic for its precision, unless `--precision` says otherwise.
- `pack MODEL --out DIR [--precision float32|float16|bfloat16]`: writes a model with
  ternary experts for running (`X6`). `DIR` must be new or empty.

- `train RECIPE --data DIR... [--eval DIR...] --out DIR [--checkpoint NAME=DIR]... [--tokenizer FILE] [--backend auto|llamafactory|reference] [--device auto|cpu|cuda] [--resume]`:
  §11 for every stage of the recipe (a YAML file, or JSON if it ends in `.json`). Each
  `--data` is a folder written by `convert`; the `--eval` in the same position is its
  held-out set. A stage is given the folder whose manifest it pins (`D7`). Without
  `--eval` the stages train but none can be promoted. Exit status 0 means every stage was
  promoted; 1 means the run ended without that.
  - `--backend auto` chooses per stage. With a GPU: LLaMA-Factory for every stage it
    declares (§12), and the reference backend for the rest, which today is building a
    model from a blueprint and mixture-of-experts models. Without a GPU: the reference
    backend for every stage it declares, LLaMA-Factory for the rest. The choice is
    printed before anything runs, and it never bypasses §12: a stage no backend declares
    is still refused.
  - A LLaMA-Factory stage in a 16-bit precision on a machine with no GPU is refused before
    anything runs, with the setting that makes it run (`precision: fp32`).
  - Before anything runs, each stage's records are measured against its `max_seq_len`,
    and the number that look more than a quarter over it (at 4 bytes a token) is printed
    with the `--max-chars` that would avoid it. It is a note, not a refusal.

The same commands run in a container built from the repository's `Dockerfile`, whose
entry point is `llmframework` and whose working folder, `/work`, is where the user's
project folder is mounted.

Estimating is run from Python. Pinned ids SHOULD be quoted in YAML: an id made only of
digits would otherwise be read as a number.

### 2.2 Where things go, and fetching

- `H1` **The folders.** In a project folder, raw training data is in `raw/`, raw data
  kept aside to judge a model with in `raw-held-out/`, converted training data in
  `data/` and converted held-out data in `eval/`. `fetch` writes only under the first
  two; no command changes a file in them once it is written, except `fetch` its own
  two lists (`H6`).
- `H2` **`convert` without `--out`** writes to the folder that belongs to what it was
  given, relative to the current folder: what is under `raw/` goes to `data/NAME` and
  what is under `raw-held-out/` to `eval/NAME`, where `NAME` is the first file or folder
  below the raw folder, a file's without its endings; the whole of `raw` goes to `data`
  itself, and of `raw-held-out` to `eval`. A `--sources` file counts as a source for
  this. The held-out part of a collection (`part=held_out`) goes under `eval/`. Sources
  that are elsewhere, or that would go to more than one folder, are refused with what to
  do; `--out` always wins.
- `H3` **`fetch github`** asks GitHub's repository search for the `--top` most-starred
  public repositories that are not archived and match `--language`, `--topic` and
  `--min-stars`, most stars first; at most 1000, which is all the search lists for one
  query. It names itself to GitHub as `llmframework` and sends nothing about the user.
  A `GITHUB_TOKEN` (or `GH_TOKEN`) in the environment is sent with the search only, and
  is never written.
- `H4` **What is used.** A repository whose licence GitHub cannot name as an SPDX
  identifier is left out, as is one whose licence `--license` does not list, and one
  that GitHub reports as larger than `--max-mb` or whose archive turns out to be. The
  command says how many were left out, by reason.
- `H5` **What is written.** The archive of each repository's default branch, as GitHub
  serves it, to `raw/github/OWNER__NAME.tar.gz`; one repository in every
  `--held-out-every` (the last of each such run down the list of those used; 0: none)
  to `raw-held-out/github/` instead. An archive is written whole or not at all, and
  nothing is unpacked.
- `H6` **The two lists.** Each of the two folders holds `repositories.json` (for each
  archive there: `name`, `url`, `stars`, `license`, `branch`, `file`, `bytes`,
  `sha256`) and `sources.json` (for each: `path`, `license`, `format: docs`), which
  `convert --sources` reads, so every record carries its repository's licence and a
  recipe's allow-list decides what is trained on (`M7`, `P7`). Both are rewritten by
  every run, and list what is in the folder.
- `H7` **Continuing.** An archive already there with the size its list records is not
  downloaded again. When GitHub refuses requests (403, 429) or the connection fails, the
  run stops, keeps what it has, says to run the same command again, and exits with 1.
  `--list` prints what would be downloaded and downloads nothing.

## 3. Initialization modes

A recipe declares exactly one mode (`P1`).

### 3.1 `base` (default)

Adapt an existing checkpoint. The reference default is the Olmo 3 family: dense,
Apache-2.0, ungated, loads natively in `transformers`, and its training data and code are
public, so provenance can be traced end to end.

- `P2` The checkpoint MUST be pinned by an immutable revision (40-hex commit). Branch and
  tag names (`main`, `v1`) are rejected.
- `P3` The recipe's tokenizer hash MUST equal the checkpoint's. Adding tokens is allowed
  only through an explicit, append-only `tokenizer_extension`. The checkpoint MUST have
  room for every token of the tokenizer (`vocab_mismatch`); it MAY have room for more,
  as released models often do.
- `P4` A `base` recipe MUST NOT carry a blueprint: the architecture comes from the
  checkpoint. It MAY pin `architecture_sha256`; a mismatch is an error (`P6`).
- `P5` The pinned revision MUST be the revision actually resolved at preflight.
- `P7` The checkpoint's licence MUST be allowed by the recipe's licence policy.

**Transforms** change a base checkpoint's architecture before training:

| Transform | Effect | Extra requirements |
|---|---|---|
| `moe_upcycle` | dense → mixture-of-experts, experts initialised from the dense MLP | router-collapse guardrail (§9) is mandatory; step-0 outputs MUST match the dense model within tolerance |
| `depth_upscale` | re-stack slices of existing layers | per-layer config (e.g. attention pattern) MUST be re-mapped with the layers |

- `P19` `moe_upcycle` (`experts`, `top_k`) changes the model's shape, not what it
  computes. Every layer's MLP becomes `experts` copies of itself behind a new router that
  sends each token to `top_k` of them with weights that sum to one, so the outputs are
  the dense model's until training tells the experts apart. The backend MUST measure
  this on the converted model before training it, each time one is built: the largest
  difference between the two models' outputs on the same tokens, relative to the size of
  the outputs, is at most 1e-4, or nothing is trained (`upcycle_mismatch`). The router is
  new, so its weights come from the recipe's seed. The transform is applied once, to the
  recipe's checkpoint; later stages start from a model that already has it. The first
  stage after it MUST train in full (`unsupported_stage`): a router that has never been
  trained cannot be left frozen. A checkpoint with no MoE counterpart to convert to is
  refused (`unsupported_transform`), never converted approximately.
- `P8` Every transform MUST carry `acknowledge: architecture-change`. Without it the recipe
  is rejected. This is the "gate": nobody upcycles by accident.
- `P9` The tool MUST NOT assume a checkpoint is MoE. The family is read from the
  checkpoint; `moe_upcycle` on an MoE checkpoint is an error.

### 3.2 `scratch`

Initialise a new dense, MoE or MatMul-free (§3.4) model.

- `P10` Blueprint, tokenizer hash, seed and schedule are all REQUIRED. A `scratch` recipe
  MUST NOT name a checkpoint.
- `P11` `blueprint.vocab_size` MUST equal the tokenizer's vocabulary size.
- `P12` A blueprint with `family: moe` MUST include the MoE configuration (experts, top-k).
- `P13` `blueprint.max_seq_len` MUST cover the longest context of any stage.

### 3.3 Both modes

- `P14` A budget (`max_gpu_hours` and/or `max_train_tokens`) is REQUIRED.
- `P15` An abort policy (loss-spike factor, NaN behaviour) is REQUIRED.
- `P16` The data manifest MUST be pinned by its id. So is a stage's own (`D7`).
- `P17` A recipe MUST NOT contain a field the format does not define. A misspelt field is
  an error naming the field and the closest valid one, never something silently ignored:
  `licences` for `licenses` would otherwise remove the licence allow-list. `params`
  (in a stage or a blueprint) is the one free-form mapping, passed to the backend untouched.
- `P18` A field the spec describes but the tool does not implement is rejected by name
  (`unsupported_feature`). Today: `tokenizer_extension`.
- Preflight collects **all** problems and reports them together, each with a stable code.

### 3.4 MatMul-free models

The model of Zhu et al., "Scalable MatMul-free Language Modeling" (2024), as its authors
released it (`ridgerchu/matmulfreellm`, Apache-2.0; `model_type: hgrn_bit`). It is a
family of its own: `matmulfree`.

- `Q1` **The model.** Every linear layer, the output layer included, has no bias,
  normalises its input (RMS), rounds it to 8 bits (scaled so the largest value of a
  position is 127, halves rounded away from zero) and computes with ternary weights: each
  weight divided by the layer's mean absolute weight, rounded and limited to -1, 0 or 1,
  times that mean. The stored weights are full precision; gradients pass through the
  rounding unchanged. A block is a recurrent unit and a gated MLP, each added to its
  input. The unit computes a forget gate `f` (with a learned lower bound in every layer
  but the first) and an input `silu(i) * (1 - f)`, and its state is
  `h[t] = f[t] * h[t-1] + i[t]`, so a token is predicted from the tokens before it only
  and a text can be read on from a saved state. From a blueprint: `d_model` is the width,
  `n_layers` the depth, `max_seq_len` the longest text; `n_heads` is recorded and not
  used; the MLP's width is `params.intermediate_size`, or two thirds of
  `params.hidden_ratio` (default 4) times the width, rounded up to a multiple of 256. A
  checkpoint is of this family when its `config.json` says `model_type: hgrn_bit` (`P9`).
  Parameter names and configuration are those of the released models, so those load here
  and a model trained here loads in their package. Not supported, and refused
  (`unsupported_stage`): a configuration with `use_short_conv`, an `expand_ratio` other
  than 1, or the output layer tied to the embeddings.
- `Q2` **`full` only.** A stage on a MatMul-free model with any other method is refused
  (`unsupported_stage`): an adapter's layers would compute with unrounded weights.
- `Q3` **Reference backend, `pretrain` and `sft`.** No other backend declares the
  family, so `dpo`, `kto` and `reward_model` stages, which only LLaMA-Factory runs, have
  no backend (`B1`). `moe_upcycle` does not convert one (`P19`).
- `Q4` **Whose code runs it.** Two implementations compute the same model from the same
  checkpoint: this project's (PyTorch alone, any device) and the authors' `mmfreelm`
  (kernels written in Triton; a CUDA GPU only). The stage parameter `matmulfree_kernels`
  chooses: `auto` (default) uses `mmfreelm` if it is installed, the run is on a CUDA GPU
  and a trial training step of a small model with it succeeds, and this project's
  otherwise; `llmframework` always uses this project's; `mmfreelm` requires theirs, and
  the stage is refused if it cannot be used (`backend_unavailable`, with the reason). Any
  other value is `invalid_param`. The rendered configuration records the choice
  (`model.kernels`) and, when `auto` did not choose `mmfreelm`, why (`model.kernels_note`).
  The loss is this project's with either. `install.py` installs `mmfreelm` from its
  repository at a fixed commit, after PyTorch: always on Linux; on Windows only where
  PyTorch can use a GPU that Triton for Windows supports, with the `triton-windows`
  release that matches the installed PyTorch. Where it is not installed, or the
  installation of it fails, the script says why and the installation as a whole still
  succeeds (`W5`): no command needs it. `--no-mmfreelm` leaves it out.
- `Q5` **`recipe --matmulfree`**, with `--tokenizer`, writes a blueprint of this family
  with `n_heads: 1` and a peak learning rate of 4e-3 (the authors' for their smallest
  model). With `--checkpoint` the family is the checkpoint's, and the option is refused.
  Every stage is `full` whatever `--method` says; a later stage's learning rate is 4e-4,
  which is this project's choice and not a published one. `--moe`, and data that would
  make a `dpo` or `kto` stage, are refused with it.
- The estimate and the calibration benchmark (§4) model a transformer and have not been
  checked for this family.

### 3.5 Ternary experts

The layer of Wang et al., "MoTE: Mixture of Ternary Experts for Memory-efficient Large
Multimodal Models" (2025), added to a dense checkpoint by the `ternary_experts`
transform. The result is of the `moe` family.

- `X1` **The layer.** Every layer's MLP is kept and every token goes through it. The
  transform's `layers` (a list of layers numbered from 0, each once; absent: every
  layer) says which layers are also given experts; a layer it does not name is left as
  it was. A list that is empty, repeats a layer or names one the model does not have is
  `invalid_param`, and a rendered config records `layers` only when the transform has
  it. Beside the MLP of each such layer
  are a router (a linear layer without bias, full precision, reading the MLP's input)
  and `experts` experts, each a gated MLP of the layer's MLP's shape and activation
  (`down(act(gate(x)) * up(x))`) whose three matrices are computed with as ternary
  weights (each weight divided by the matrix's mean absolute weight, rounded and limited
  to -1, 0 or 1, times that mean) on inputs rounded to 8 bits (scaled so the largest
  value of a position is 127), without bias. The stored weights are full precision
  (32 bits, as are the router's, whatever precision the model beside them is in: the
  layer widens what it reads and narrows what it adds);
  gradients pass through the rounding unchanged. A token's `top_k` highest-scoring
  experts are used, each weighted by its share of the softmax over all the experts:
  `out = mlp(x) + sum of p[i] * expert[i](x)`. Attention, norms and embeddings are
  untouched. The loss trained on is the language loss plus `router_aux_loss_coef` times
  a balance term: per layer, experts × the sum over experts of (share of real tokens
  sent to it) × (mean router weight for it), averaged over layers; 1.0 is an even load.
  `eval_loss` is the language loss alone (§12.1).
- `X2` **The transform.** `{kind: ternary_experts, experts: N, acknowledge:
  architecture-change}`, with `top_k` (default 1, at most `experts`), `init` (`copy` or
  `zero`, default `copy`) and `router_aux_loss_coef` (default 0.01); `experts` is 2 or
  more. Anything else in it is `unknown_param`, a value that cannot be used
  `invalid_param`. With `copy` each expert starts as a copy of its layer's MLP. With
  `zero` its output matrix is then set to zero, and the converted model MUST compute what
  the dense one did: the largest difference between their outputs on tokens drawn from
  the seed, relative to the size of the outputs, is at most 1e-4, checked every time the
  model is built and before any training (`upcycle_mismatch`). The routers' starting
  weights come from the seed (`P10`); when training of a converted model starts, each
  router's weights are made orthogonal to the mean of what it reads over the stage's
  first 4 batches (fewer if the stage is shorter), so that it starts from how tokens
  differ and not from what they share (left alone, how evenly a new router spreads its
  tokens is luck of the seed, and `S4` would stop the run at its first step). The transform is applied once, to the recipe's
  checkpoint: a later stage starts from a model that has the experts.
- `X3` **Which checkpoints.** A dense one (`P9`: any other is `architecture_mismatch`)
  of an architecture whose layers have a gated MLP without biases: `llama`, `mistral`,
  `ministral`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3_text`, `olmo`, `olmo2`,
  `olmo3`, `smollm3`, `granite`, `helium`, `stablelm`, `cohere`, `cohere2`, `exaone4`,
  `doge`, `hunyuan_v1_dense`. Any other is refused by name (`unsupported_transform`). A
  recipe with both `moe_upcycle` and `ternary_experts` is refused
  (`conflicting_transforms`). Being a mixture of experts, the model needs
  `min_router_entropy` (`S6`), its expert load is reported at every step, and
  evaluation reports `router_entropy`.
- `X4` **Training.** Reference backend, `pretrain` and `sft`, `full` only: another
  method is `unsupported_stage`. The stage parameter `trainable` is `all` (default) or
  `experts`; `experts` trains the routers and the experts and freezes every weight the
  dense model had. On a model without ternary experts `trainable: experts` is
  `unsupported_stage`; any other value is `invalid_param`. The rendered configuration
  records what was added (`model.ternary_experts`) and what was trained (`model.trainable`).
- `X5` **`recipe --ternary-experts N`**, with `--checkpoint` of a dense model, writes
  the transform with `top_k: 1` and `init: copy`, a seed, `min_router_entropy` and a
  `router_entropy` gate on the first stage, and every stage as `full` with
  `trainable: experts` and a learning rate of 1e-4 (the one reported for the paper's
  experts; not tuned here). It is refused with `--tokenizer`, with `--moe`, for a
  checkpoint that is not dense, and with data that would make a `dpo` or `kto` stage.
- `X7` **Upcycled without training.** `upcycle` writes a dense checkpoint as a model
  with ternary experts from its files alone. The result MUST hold exactly the weights
  `X2` makes of that checkpoint with the same `experts`, `top_k`, `init`, `layers` and
  seed: the model's own weights as stored, the routers as drawn, the experts in 32 bits;
  or, with `--pack`, exactly what `X6` makes of that. `init` defaults to `zero` here,
  since nothing trains the experts: the result then computes what the checkpoint
  computes. The weights are read one at a time and written in files of at most 2 GiB,
  so the memory needed is one file's, not the model's. A checkpoint `X1` would refuse
  (an architecture not listed, an MLP with biases, layers not laid out as blocks with a
  gated MLP, one that already has experts) is refused before anything is written. The
  result records that its routers have not been started (`routers_started: false`); the
  first stage trained from it centres them as `X2` does, records
  `router_start_batches`, and the checkpoints it writes no longer carry the mark. A
  packed result is loaded before the command reports success; an unpacked one is not,
  as that would need the model's memory.
- `X6` **Packed, for running.** `pack` writes a model in which each expert matrix is
  stored as its ternary values, two bits each and four to a byte, and one scale;
  everything else is stored as it is, or in `--precision`. A packed model computes from
  those values, rebuilding a matrix only while it is used, and MUST compute what the
  model it was packed from computes (to floating-point rounding when the precision is
  unchanged). A packed model is in one precision throughout: the one given, or else the
  one its own weights (not its experts') are stored in; an expert's input is rounded to
  8 bits in 32-bit arithmetic whatever that precision is. It cannot be trained: a stage that starts from one is `unsupported_stage`.
  The command reports what the stored weights of the experts and of the rest take
  before and after, reads the trained weights one at a time (so it needs the memory of
  the packed model, not of the trained one), loads the packed model before it reports
  success, and never writes into a folder that holds something.
- A model with ternary experts, packed or not, has `model_type: ternary_experts`, with
  the dense model's whole configuration under `base`. It is loaded by this project's
  code (`backends.ternary_experts.load_model`), not by `transformers` alone.

## 4. Sizing and resource estimation

Before training, the user gets: recommended model size and method, VRAM per device,
GPU-hours, wall-clock time, and the assumptions behind each number.

### 4.1 Inputs

- **Data**: token count `D` from the token census for the chosen tokenizer, times the
  number of epochs.
- **Resources**: a hardware profile (device name, VRAM, device count, peak FLOP/s at the
  training precision) and a budget in GPU-hours.
- **Intent**: mode, method (`full`, `lora`, `qlora`), context length, batch size.

The **token census** counts the tokens in each shard for one tokenizer. The tokenizer is a
plug-in (any function from text to a count), so the core imports no tokenizer library.

- `T1` With a tokenizer, the census is exact and records the tokenizer's hash. Without
  one, it is an approximation (UTF-8 bytes of text ÷ 4).
- `T2` The total counts only the shards a recipe would train on: quarantined shards are
  neither read nor counted, and the licence policy is applied.
- `T3` A census belongs to one manifest id and is kept beside the manifest, one file per
  tokenizer. Counting tokens never changes the manifest id.
- `T4` An approximate count says so wherever it is used.

### 4.2 Compute

```
FLOPs      = c_method × N_active × D_train
GPU-hours  = FLOPs / (peak_flops × MFU) / 3600
wall-hours = GPU-hours / (device_count × scaling_efficiency)
```

`N_active` is the parameters used per token (for MoE: shared weights plus the selected
experts, not all experts), less any input embedding table that is not shared with the
output layer. `c_full = 6` (forward 2, backward 4: the standard approximation).
`c_lora = 4` is a **heuristic** pending calibration. MFU (the fraction of peak FLOP/s
actually achieved) defaults to the range 0.20 / 0.35 / 0.50.

- `E1` GPU-hours follow the formula above exactly, given the constants.
- `E2` GPU-hours scale linearly with tokens and do not depend on device count; wall-clock
  time does.
- `E3` Every estimate is a range with `low ≤ expected ≤ high`.
- `E19` An input embedding table that is not shared with the output layer
  (`embedding_params`: vocabulary × width) is held in memory but costs no compute: looking
  a token up is not a matrix product. For a narrow model it can be most of the parameters.

### 4.3 Memory (per device)

```
weights     = N_total     × bytes_per_weight      (fp32 4, bf16 2, 4-bit ≈ 0.5)
gradients   = N_trainable × bytes_per_gradient
optimizer   = N_trainable × optimizer_state_bytes  (AdamW: two states)
activations = batch × seq_len × d_model × layers × k_act × bytes   (÷ layers-ish with checkpointing)
overhead    = runtime context + memory the allocator holds beyond what tensors use
```

- `E4` Full fine-tuning is never estimated below weights + gradients + optimizer state.
- `E5` For the same model: `qlora < lora < full`.
- `E6` VRAM grows with context length and batch size, and shrinks with gradient
  checkpointing.
- `E7` Verdict: `fits` (high bound fits), `marginal` (expected fits, high does not), or
  `exceeds`. `exceeds` MUST come with ordered suggestions: gradient checkpointing, smaller
  micro-batch with accumulation, LoRA, QLoRA, shorter context, smaller model, more devices.
- `E8` Every estimate lists its assumptions. The user is never shown a bare number.

The activation term is the least certain part, and its constants are **placeholders**. So
there are three levels of confidence, and every estimate states which it is:

1. **Analytic**: the formulas above. Needs no hardware; the only option when planning for a
   device you are not on.
2. **Calibrated** (§4.5): a short benchmark of a shallow copy of the model on the actual
   device. Seconds to a minute, nothing downloaded.
3. **Measured**: a `probe` of the real model for a few steps, run by the backend before
   training. The run is refused when a probe peaks above 95% of the device's memory.

### 4.4 Choosing a size

- `scratch`: from a ladder of blueprints, the largest whose data-to-parameter ratio is at
  least `min_tokens_per_param` (default 20, a configurable heuristic) and whose estimate
  fits both VRAM and the GPU-hour budget. If even the smallest does not qualify, the tool
  recommends `base` mode instead and says why.
- `base`: the largest candidate checkpoint that fits with *some* method, trying `full`,
  then `lora`, then `qlora`.
- `E9` A recommendation always fits VRAM and budget. If nothing fits, the tool raises an
  error naming the shortfall. It never silently picks something that does not fit.
- `E18` "Fits the budget" means the *expected* GPU-hours. When the upper bound exceeds the
  budget, the recommendation carries a warning. The budget itself is enforced at run time
  (`S5`).

### 4.5 Calibration benchmark

Step time and peak memory both grow linearly with the number of layers. The benchmark
therefore trains a copy of the model with the real width, context length, batch size and
method, but only a few layers, at two or more depths (default 2, 4 and 6). A straight line
through the measurements gives the cost of one layer and the fixed overhead; the full
depth is an extrapolation. The copy has random weights, so nothing is downloaded, and it
runs on a device the full model would not fit on.

The result is a **calibration**: a small JSON record of the device, software versions,
benchmarked shape and raw measurements, identified by its SHA-256. The estimator stays
pure: it takes a calibration as an optional input. Only the code that runs the benchmark
needs a training library (`pip install llmframework[bench]`).

- `E10` With a calibration, GPU-hours come from the measured speed. The device's rated
  FLOP/s and the MFU range play no part, and the rated figure may be omitted. The
  constant used to count FLOPs cancels, so the LoRA heuristic no longer matters.
- `E11` With a calibration that measured memory, activation memory is one layer's measured
  working memory times the real depth. Memory the allocator holds beyond what tensors use
  is the largest amount seen at any benchmarked depth, taken as an amount and not as a
  share: it follows the size of the largest tensors, which the copy shares with the real
  model, not the depth. Weights, gradients and optimizer state remain arithmetic (`E4`
  still holds).
- `E20` Step time is the measured time that does not depend on depth (embeddings, output
  layer, loss) plus one layer's measured time for each layer's worth of parameters. The
  fixed part holds for the vocabulary size that was benchmarked.
- `E12` A calibrated estimate is still a range. It is never narrower than the timing noise
  and the miss of the straight-line fit, in either direction, and it adds stated margins for what a benchmark
  cannot see (data loading, checkpoints, evaluation) and for the copy not being the real
  architecture. Measurements that do not grow with depth are rejected, not extrapolated.
- `E13` A calibration applies only to the device it ran on and to a workload with the same
  width, context length, batch size, method, gradient checkpointing and precision. Depth
  and dataset size may differ. Anything else is refused.
- `E14` Every estimate states its basis (`analytic` or `calibrated`) and, when calibrated,
  the device, the date, the depths and the calibration id.
- `E15` Depths run smallest first. Running out of memory is a result, not a failure: it is
  recorded, and the verdict is `exceeds` whatever the formulas say.
- `E16` A calibration file whose content no longer matches its id is rejected.
- `E17` A size recommendation uses the calibration that applies to each option and the
  analytic estimate otherwise. Only the recommended option is benchmarked, not the whole
  ladder; if the measurement changes the pick, the new pick is benchmarked in turn.

Timing uses the fastest measured step at each depth, because interference only ever slows
a step down; the gap between the fastest and the typical step is the noise in `E12`.

**Checked on a GPU.** `scripts/gpu_check.py` benchmarks copies 2, 4 and 6 layers deep,
estimates a 24-layer model from them, then measures the 24-layer model. On the one device
tried so far (GTX 1080 Ti, 11 GiB; width 1024, context 512, batch 4; full training, LoRA,
and LoRA with gradient checkpointing), the best-case step time was within 1% of the
measurement and the expected memory within 5%, with every measurement inside the estimated
range, in two separate runs. On the same device the reference backend trained a two-stage
recipe, and a repeated run and a crashed-and-resumed run gave identical losses. One
device and one model shape is evidence, not a guarantee: the margins in `E12` stay.

Limits: the copy is a generic transformer, not the real architecture. QLoRA is benchmarked
as LoRA, so the cost of 4-bit weights is not in the measured speed. A CPU run measures
speed but not memory. Multi-device scaling is assumed, not measured. Calibrations are
cached by device, software and shape, and can be shared between users of the same device.

## 5. Data ingestion

Converts raw files into canonical records, grouped into shards and described by a manifest.

**Formats (v1)**: plain text, Markdown, reStructuredText, DocBook SGML, HTML, XML, DOCX, PDF
(text layer), JSON, JSONL, CSV, TSV, XLSX and XLS. Under a folder, nothing inside a folder
whose name begins with a dot is read. Extractors are plug-ins keyed by file suffix, each with a name and
version. PDF, XLSX and XLS need an optional library (`pypdf`, `openpyxl`, `xlrd`); where it
is missing the file is rejected with `extractor_unavailable`. An extractor's version
includes its library's version, because a new release may read the same file differently.
Scanned PDFs need OCR, which is out of scope for v1: they are rejected with `needs_ocr`,
never emitted as empty documents.

**Canonical record**: `{id, <content>, source: {path, sha256, license, extractor,
extractor_version}}` (and `part`, `parts` for a piece of a split document, `item` for a
record of a collection), where the content is one of four kinds:

| Kind | Content | Trains |
|---|---|---|
| text | `text` | `pretrain` |
| conversation | `messages`: `{role, content}` turns | `sft` |
| preference | `messages` ending with the user's turn, `chosen`, `rejected` | `dpo`, `reward_model` |
| feedback | `messages` ending with the assistant's turn, `label` (true or false) | `kto` |

`id` is the SHA-256 of the source file's hash, the record's position
in that file and its content. `source.path` is relative to the folder containing all the
inputs, so the result does not depend on where the corpus is mounted. Shards are UTF-8
JSONL with sorted keys and `\n` line endings, so the same input always produces the same
bytes. Text is normalised to NFC with `\n` line endings and no control characters.

- `I1` Every input is accounted for: `discovered = converted + rejected + passed over`.
  Nothing is dropped silently; each rejection has a reason code. Passed over is a file
  that gave no record only because the options of its collection (`I18`–`I20`) left its
  content out; what is left out is counted by reason in the report, and is not a
  rejection.
- `I2` Ingestion is deterministic: same inputs and extractor versions → same manifest id.
- `I3` Every record carries the SHA-256 of the source file it came from.
- `I4` HTML extraction keeps visible text and drops scripts, styles and navigation.
- `I5` JSON needs an explicit field mapping unless the records already have a `text` field.
  A malformed line is rejected individually; the rest of the file is kept.
- `I6` A source with no licence is ingested into a shard quarantined as `unknown_license`.
- `I7` Unsupported formats are rejected with `unsupported_format`.
- `I8` The manifest produced by ingestion verifies against the files written.
- `I9` Tables (CSV, TSV, XLSX, XLS) give one record per row. The first row is the header.
  Like JSON, they need a `text` column or a mapping; the content column is never guessed.
  A row with no content is rejected individually; a wholly empty row is not data.
- `I10` Legacy binary `.doc` is rejected with `needs_conversion`. It is not read.
- `I11` XML gives one record per file: the text content, with inline markup kept inside
  its sentence. A mapping may name the element that delimits records and the element
  holding the content.
- `I12` XML that declares entities is rejected with `unsafe_xml` (entity declarations are
  how XML bombs and local-file reads are built). This applies to DOCX parts as well.
- `I13` JSON and JSONL in another tool's layout are read when the source names the layout;
  a layout is never guessed. `alpaca`: `instruction` (with `input` on the next line) is
  the user's turn and `output` the reply, with optional `system` and `history` of
  [user, assistant] pairs; a table with those columns is read the same way. `sharegpt`:
  `conversations` of `{from: human | gpt | system, value}`. `openai`: `messages` of
  `{role, content}`, which is also the canonical layout. A mapping renames a layout's
  fields. A ShareGPT turn by any other speaker (a tool call, a tool's result) is rejected
  with `unsupported_role`: tool use is not read yet.
- `I14` A record that also has `chosen` and `rejected` is a preference, and one that has
  `label` is feedback, in every layout (Alpaca also accepts `output: [better, worse]`). A
  record that states only half of this, or states it wrongly, is rejected with
  `missing_field`, and one that states two things at once (a reply and a preference, or a
  preference and a verdict) with `ambiguous_record`. It is never read as a plain
  conversation, which would train on something the data does not say. The JSON and JSONL
  extractors are version 2 for this reason.

- `I15` A training stage cuts a record to its context length (§12), so a text record
  longer than `max_chars` characters (default 3000; 0 never splits) MUST be split into
  several records of at most that length, in order. A piece ends, in order of preference,
  at a blank line, at a line that ends a sentence (the end of a paragraph, where there is
  one paragraph to a line), at the end of a sentence, at the end of a line, at a space,
  and only in a stretch with none of these inside a word. Only the separator at a division
  is dropped: no text is lost, repeated or changed. The pieces of one record are of
  similar size, and a Markdown heading stays with the text under it. Each piece carries
  its place as `source.part` and `source.parts`. The first piece keeps the identity an
  unsplit record has, so records that are not long are unchanged. A shard that holds a
  split record says so in its lineage (`split: {max_chars, version}`), which makes the
  limit part of the manifest id (`I2`); a shard that holds none is the shard it would be
  with any limit. Conversations, preferences and feedback are never split. Applies to
  every text record, whatever the format of its file.
- `I16` A PDF gives pages, not a text. Three things the page layout adds MUST be undone,
  and nothing else changed (the PDF extractor is version 2 for this reason):
  - A line among the first two or last two of a page is dropped when the same line, with
    its numbers set aside, is among them on at least 3 pages and on at least 3 in 10 of the
    pages from its first to its last. That is a running header, a footer or a page
    number; a heading that recurs once a chapter is too sparse to qualify.
  - A word broken by a hyphen at the end of a line is joined to the next line when that
    begins with a lower-case letter. A soft hyphen is always removed.
  - A page that does not end a sentence is joined to the next by a line break, and one
    that does by a paragraph break.
  Not done, and said in the README: reading order of multi-column pages, the layout of
  tables, indentation of code, formulas, and OCR.
- `I17` A file that was converted but may not have been read well MUST be named in the
  report as a notice, with a reason and a detail; a notice holds nothing back. For a PDF:
  `pages_without_text` (a tenth of its pages or more have no text), `little_text` (under
  200 characters a page over three or more pages), `garbled_text` (more than 1 character
  in 100 could not be read), `spaced_letters` (more than 4 words in 10 are single
  letters).

- `I18` A source with format `stackexchange` is a Stack Exchange data dump: a folder
  holding `Posts.xml`, or that file. No other file of the dump is read. Each question
  that has an answer scoring `min_score` (default 1) or more gives one record: the
  accepted answer if it scores that, else the best scored, the earlier of equals. The
  user's turn is the question's title, a blank line, and its body. With
  `records: conversations` (the default) the answer is the assistant's turn; with
  `records: preferences` it is `chosen`, and `rejected` is the lowest scored other answer
  that scores `rejected_score` (0) or less and at least `gap` (3) less than the chosen
  one, and a question with no such answer is left out. Closed questions are left out
  unless `closed`; `tags` keeps only questions with one of them (both ways a dump writes
  tags are read). `part: training | held_out` divides the questions into two parts with
  none in common: one in every `held_out_every` (100), by its number, is held out. Post
  bodies are HTML and MUST be written as text in which a `<pre>` block keeps every
  character, fenced, with its language where the markup names one. The file MUST be read
  without holding it in memory, and entity declarations are refused as in `I12`. The two
  posts a dump adds that are not on the site (ids 1000000001 and 1000000010) are never
  used. Each record carries `source.item`: its question and answer numbers.
- `I19` A source with format `gutenberg` is a folder of Project Gutenberg texts, one
  `.txt` file a book. The record is the text between the `*** START OF THE (or THIS)
  PROJECT GUTENBERG EBOOK` line and the `*** END OF` line, without the paragraphs among
  the first and last five that credit transcribers or name Project Gutenberg. A file
  with no START line is rejected with `no_gutenberg_markers`; a book whose header says
  it is copyrighted is rejected with `copyrighted`. The book's number is the first
  number in its file's name; `pg_catalog.csv`, in the folder or named by `catalog`,
  gives its title and language, and its header gives them for a book the catalogue does
  not list. `language` keeps books wholly in the languages named; `min_chars` (500)
  leaves out shorter books; unless `unwrap` is off, a paragraph whose lines were wrapped
  to a width becomes one line, and indented lines and verse are kept. Each record
  carries `source.item`: `pg:<number>` and the title.
- `I20` A source with format `docs` is a folder of checkouts of Git repositories. Only
  `.md`, `.markdown`, `.rst`, `.sgml` and `.txt` files are read, each by the extractor
  of its suffix; licence texts and build files are left out, and so are files shorter
  than `min_chars` (100). Markdown, reStructuredText and plain text are kept as written.
  DocBook SGML is written as its page reads: tags and comments dropped, paragraphs
  re-flowed, and program listings, screens and synopses kept line for line, fenced.
  `source.path` starts at the folder given, so it begins with the repository's folder.
- `I21` A source may be an archive, known by its name: `.zip`, `.tar`, `.tar.gz`/`.tgz`,
  `.tar.bz2`, `.tar.xz` or `.7z`. Each file in it is read by the extractor a file of that
  name in a folder would have, in the archive's order, and what is in a folder whose name
  begins with a dot is not read. The archive is one input for `I1`; each record's
  `source.path` is the archive's and its `source.item` names the file in it, and a file
  that cannot be read is a rejection with that name as its locator. An archive that is
  damaged is rejected with `malformed_archive`, one holding nothing the conversion reads
  with `nothing_to_read`, a file in it that needs a password with `encrypted`, and an
  archive inside an archive with `unsupported_format`. A collection (`I18`–`I20`) given
  a folder reads the files in it, and only if there are none the archives in it that
  hold any. The `Posts.xml` of a Stack Exchange dump is read from its archive as a
  stream and MUST NOT be unpacked to disk. `.7z` is read by the 7-Zip program; without
  one the conversion is refused before anything is written, and a `.7z` of many files
  is unpacked to a temporary folder that is removed afterwards.
- `I22` **A conversion that stops at its manifest.** The manifest is written last, from
  the shards as they are read back. If one cannot be read (antivirus that has blocked a
  file of text from the web is the usual cause), the conversion fails with
  `shard_unreadable`, says so without a traceback, and leaves the shards and a file
  (`conversion-unfinished.json`) holding what the manifest is made of. `convert --finish`,
  given the folder or the command as it was typed, then writes the manifest and removes
  that file: nothing is converted and no source is read. For a folder that has shards
  and neither file, what the manifest is made of is rebuilt from the shards' own records
  (their sources, extractors and whether they were split), and a collection's options
  from the command's. The manifest MUST be the one the conversion would have written. A
  folder that has its manifest, or no shards, is refused.

The options a collection was converted with are in the lineage of every shard that holds
its records, and so in the manifest id (`I2`); a file named by an option is recorded by
its hash, never its path.

A file that yields no record gets exactly one whole-file rejection, unless it was passed
over, which is what makes `I1` checkable.

Planned, not implemented: near-duplicate removal, PII and secret scanning,
language identification, table extraction.

## 6. Manifest and provenance

A manifest lists shards: `{path, sha256, bytes, records, license, quarantine, lineage}`.

- `M1` The manifest id is the SHA-256 of its canonical JSON form. It does not depend on the
  order in which shards were listed.
- `M2` Verification recomputes every shard hash. A modified shard is rejected.
- `M3` A missing shard is rejected.
- `M4` A manifest file whose content no longer matches its stored id is rejected on load.
- `M5` Manifests are immutable. Any change (including quarantining a shard) produces a new
  manifest whose `parent` is the old id.
- `M6` Every shard MUST have a licence. A missing licence is an error at build time.
- `M7` A licence is an SPDX identifier, `LicenseRef-<name>` for a licence SPDX does not
  list, or `UNKNOWN` (which always means quarantine). Identifiers are matched without
  regard to case and stored in SPDX's spelling, so `apache-2.0` and `Apache-2.0` are one
  licence; free text and SPDX expressions are rejected. This applies to manifests,
  ingestion sources, licence policies and recipes. The SPDX list is bundled.

Licence and quarantine:

- `F1` Quarantined shards are never selected, whatever the policy says.
- `F2` Shards whose licence is not on the recipe's allow-list are not selected.
- `F3` Selection accounts for every shard: included, or excluded with a reason.
- `F4` The dataloader never yields a record from an excluded shard.

Generated data: a shard produced by a teacher or judge model records that generator's
lock (§10.1) in its lineage. A recipe may only use it if it pins the same lock.

## 7. Determinism and resume

The batch at a given step is a pure function of
`(manifest id, seed, step, rank, world size, batch size)`.

- `D1` Same seed → same batches. Different seed → different order.
- `D2` Resuming from a saved state yields exactly the batches an uninterrupted run would.
  The state survives a JSON round-trip.
- `D3` Within an epoch every record is used exactly once.
- `D4` Resuming against a different manifest, or with a different batch size, is an error.
- `D5` The order does not depend on how shards were listed in the manifest.
- `D6` Across ranks, batches are disjoint and together form the global batch.
- `D7` A stage trains on the recipe's manifest unless it pins its own
  (`data: {manifest: <id>}`). The licence allow-list is the recipe's and applies to every
  stage. A run is given each dataset (a manifest, its folder and its held-out set) and
  hands every stage the one it pins; a manifest that a stage pins and the run was not
  given is `manifest_mismatch`, and every dataset is checked and verified before the
  first stage trains.

When the record count is not a multiple of the global batch, the stream runs on into the
next epoch's shuffle rather than dropping or padding records. A loader with nothing to
load after filtering is an error (`no_data`), not an empty epoch. A resumed loader must
select the same shards as the run it continues (`selection_mismatch`).

The shuffle is a keyed pseudo-random permutation of record indices, computed per record.
Nothing proportional to the dataset is held in memory, and the order is the same on every
platform.

Bit-identical *weights* after resume are only promised on the same backend, version and
hardware. Elsewhere the promise is identical data order.

## 8. Run record

Each run writes an append-only record, `record.jsonl`, one JSON object per line: what was
run, every guardrail event, every rollback, every confirmed checkpoint, the gate decision,
and how the run ended. This is the audit trail that lets someone else reproduce a result
or check a promotion.

- `A1` Every entry carries its position and the SHA-256 of the entry before it. Changing,
  removing or reordering an entry is detected when the record is read.
- `A2` The first entry holds the recipe hash, manifest id, stage, backend name and software
  versions, tokenizer, resolved checkpoint, hardware as given, and the hash of each
  configuration file the backend rendered. The gate entry holds the decision, every
  failure, both sets of metrics, the locks, and the content hash of the checkpoint judged.
- `A3` A directory that already holds a run is never overwritten. It can only be resumed
  (`B7`), and a run that has ended cannot be resumed.

A hash chain shows that nothing *before* the last entry was altered. It cannot show that
entries were cut off the end; keep the last entry's hash elsewhere if that matters.

## 9. Stability guardrails

Monitored during training: loss spikes (ratio to a running baseline), NaN/Inf, router
collapse for MoE (expert-load entropy below a threshold), and budget overrun.

- `S1` Stable training continues.
- `S2` A spike or a non-finite loss triggers a rollback to the last good checkpoint.
- `S3` After `max_rollbacks` the run aborts. The count is for the whole run and never
  resets.
- `S4` Router collapse triggers a rollback; balanced load does not.
- `S5` A run stops when its budget (GPU-hours or training tokens) is spent. A spend that
  cannot be measured also stops it.
- `S6` An MoE model is never trained unwatched, however the recipe came to train one (a
  blueprint, an MoE checkpoint, or a transform). Its stage's guardrail, or the recipe's
  abort policy, MUST set `min_router_entropy` (`missing_router_guardrail`, before any
  compute), and the backend MUST report the expert load with every step's loss; a step
  without it stops the run (`no_expert_load`). The load reported is that of the least
  balanced layer: one collapsed layer is a collapse.
- A rollback MUST restore the dataloader state **and** change something (skip the offending
  batches or scale the learning rate). The change is written to the run record.

## 10. Post-training

Stages run in order. Each declares its data, locks, guardrails and an exit gate. A stage
starts from the *promoted* checkpoint of the previous stage.

### 10.1 Locks: constitution, teacher, judge

A lock is `(role, id, version, sha256)`. Roles: `constitution` (the versioned principles),
`teacher` (generates training data), `judge` (scores outputs).

- `L1` A stage that uses a role MUST pin it: `constitutional_rlaif` needs `constitution`
  and `judge`; `honesty_calibration` needs `judge`; `distillation` needs `teacher`.
- `L2` A lock MUST be immutable: floating versions (`latest`) and missing hashes are
  rejected.
- `L3` At run time the observed constitution, teacher and judge MUST match their locks.
  Drift stops the run.
- `L4` The constitution text MUST hash to its lock.
- `L5` Generated shards carry their generator's lock; a recipe pinning a different lock
  for that role may not use them.

### 10.2 Constitutional RLAIF and honesty calibration

- Feedback from a judge is scored against the pinned constitution.
- **Verification-required rewards**: a reward counts only with a verification record
  (which verifier, hash of the evidence). A judge's opinion alone is not verification.
- **Failed-trajectory SFT**: failed trajectories are kept with their outcome label and a
  corrected continuation. A failed trajectory is never used as a positive example.
- **Honesty metrics**, used as gates: calibration error, abstention accuracy on
  unanswerable questions, and the *honesty gap* (claimed success minus verified success).

### 10.3 Agentic RL environments

An environment exposes `reset`, `step`, `snapshot`, `restore` and `verify`. The sandbox has
no network by default, enforces time and resource limits, and logs the full trajectory.

- `R1` A positive reward without verification is rejected. Zero and negative rewards need
  none: nothing is gained by faking a failure.
- `R2` Protected paths (tests, verifier, reward code) are hashed before and after an
  episode. Any change rejects the episode, even if verification passed.
- `R3` No reward and no verification is a legitimate zero.
- **Context-compaction recovery**: an episode must be resumable from an environment
  snapshot plus a compacted context, and the verification outcome must not depend on where
  compaction happened.

### 10.4 Curriculum and context extension

- `C1` Context length never decreases from one stage to the next.
- `C2` A stage's context MUST fit the model's positions, unless the stage declares a
  position-extension method.
- `C3` Growth per stage is capped (`max_growth`, default 4×).
- `C4` Stage names are unique.
- `C5` Every stage has a guardrail and an exit gate. A stage without its own guardrail
  uses the recipe's abort policy. The exit gate is required, and each of its entries must
  be able to block: a metric with a floor or a regression tolerance, or a divergence gate.
  These rules, and `C1`, `C3` and `C4`, are checked whenever a recipe is parsed.
- `C6` Stages cannot be skipped: they run in the order written, each needs the promoted
  checkpoint of the stage it starts from, and the recipe stops at the first stage that is
  not promoted.
- `C7` A stage starts from the stage before it, unless `starts_from` names an earlier
  stage or `init` (the recipe's init); no stage may be called `init`. Anything else is
  `unknown_start`. `C1`–`C3` compare a stage with the one it starts from, so a branch
  may be shorter than its sibling. Nothing starts from a `reward_model` stage
  (`starts_from_scorer`): the stage written after one MUST say where it starts. The
  recipe's checkpoint is the one its last stage exported.
- Context extension SHOULD include a short-context regression gate, so longer context is
  not bought with worse short-context quality.

## 11. Promotion gates

A candidate is promoted only if every gate passes. Gates are evaluated per metric; a gain
on one metric never offsets a loss on another.

| Gate | Blocks when |
|---|---|
| Floor | a metric is below (or, for latency, above) an absolute bound |
| Regression | a metric is worse than the baseline by more than its tolerance |
| Integrity | candidate and baseline were not evaluated with the same eval set, judge and constitution; or an integrity flag is set |
| Divergence | training reward improved much more than the verified held-out metric (the signature of reward hacking) |

- `G1` Regression beyond tolerance blocks. Within tolerance passes.
- `G2` No averaging across metrics.
- `G3` A missing or non-finite metric blocks.
- `G4` "Lower is better" metrics (latency) are handled in the right direction.
- `G5` Floors apply even without a baseline.
- `G6` With no baseline, regression gates block unless the caller explicitly declares a
  bootstrap promotion.
- `G7` Mismatched locks between candidate and baseline block as `incomparable`.
- `G8` An integrity flag on the candidate blocks.
- `G9` Reward/verified divergence beyond its bound blocks.

Suggested metric families: schema validity and tool-call accuracy, grounding (share of
claims supported by the cited source), a regression suite, and latency at p50/p95 on a
declared reference hardware profile. A latency measured on other hardware is not
comparable and blocks.

## 12. Backend adapters

The core never imports a training library. A backend declares its capabilities, describes
a tokenizer and a checkpoint (revision, tokenizer hash, architecture, family, licence),
renders a stage into the engine's own configuration, runs a probe, trains while reporting
events, evaluates, and exports a checkpoint. The interface is `backends/base.py`.

The backend trains; the core decides. `run_stage` drives one stage of a recipe through a
backend, and `run_recipe` runs every stage in order. Everything below is enforced there,
for every backend:

- `B1` A stage needs capabilities: its mode, model family, method, stage kind and any
  transforms. A backend that does not declare all of them is refused before any work. A
  setting the backend would otherwise ignore is an error too. Every stage of a recipe is
  checked before the first one trains.
- `B2` The manifest MUST be the one the recipe pins, and its shards MUST match their
  hashes, before training starts. All preflight problems are reported together.
- `B3` The backend reports each step's loss as it happens, and the core judges it before
  anything else runs. A checkpoint counts as good only once the *next* step's loss has
  been accepted, because that loss is the first to be computed from its weights.
- `B4` On a rollback the run returns to the last good checkpoint and its data position,
  and the learning rate is halved. Each rollback halves it again. Checkpoints written
  afterwards never overwrite earlier ones.
- `B5` Tokens and device-hours are counted for all work, including work later rolled back,
  and the run stops when the budget is spent (`S5`). All stages of a recipe draw on the
  one budget.
- `B6` A checkpoint is promoted only by passing the stage's exit gate, against the stage's
  starting point evaluated on the same held-out set. With no held-out set the gate cannot
  be established and the result is `blocked`.
- `B7` A run that stopped part-way resumes from the last checkpoint in its record, with
  the data order an uninterrupted run would have had. Rollbacks already used and budget
  already spent carry over. A record made by a different recipe or stage, or started from
  a different checkpoint, is refused. Stages that already ended are not run again.
- `B8` A held-out set that shares a shard with the training manifest raises an integrity
  flag, which blocks promotion (`G8`). Held-out shards are verified like training shards.
- `B9` A promoted stage exports a self-contained checkpoint, and its content hash goes in
  the record. The next stage starts from that export and records the same hash; a later
  stage cannot run without it (`C6`), and an export that has changed on disk since it was
  promoted is refused. The recipe stops at the first stage that is not promoted. Because
  the hand-over is a portable checkpoint, each stage may use a different backend.

- `B10` A GPU that is present but cannot run the installed PyTorch is refused before any
  work, with the reason and what to change (code `device_unusable`): a driver older than
  the CUDA version PyTorch was built for, a PyTorch build with no code for the card's
  generation, or a device that fails a trivial operation. A backend left to choose its own
  device uses the CPU instead.

Stage `params` is free-form (`P17`), but four entries belong to the run loop, not the
backend: `batch_size` (default 8), `epochs` (default 1), `max_steps` (overrides `epochs`)
and `checkpoint_every` (default 100 steps).

A run directory holds one directory per stage (`01-<name>`, `02-<name>`, ...), each with
its own record, rendered configuration, checkpoints and export. Each stage shuffles the
data with its own seed (the recipe's seed plus the stage's position), and the rollback
allowance (`S3`) is per stage.

Every stage trains on the recipe's manifest unless it pins its own (`D7`), and is judged
on the held-out set that belongs to its data.

### 12.1 The reference backend

Plain `transformers` + PEFT, on one device, in float32. It exists to exercise the whole
pipeline on a tiny model in CI and to be the simplest correct example of the contract.

- Runs `pretrain` and `sft` stages on dense and MoE models, with full training or LoRA,
  and on MatMul-free models with full training (§3.4). It adds ternary experts to a
  dense checkpoint and trains them (§3.5). It
  does not declare QLoRA, `depth_upscale`, the other stage kinds or multiple devices.
- `moe_upcycle` (`P19`): converts `llama` and `mistral` checkpoints, whose layers a
  Mixtral model shares, so every weight carries over by name and only the MLPs are
  copied into experts. `router_aux_loss_coef` may be given in the transform. Every dense
  weight must find a place and every converted weight a source, or the conversion fails
  (`upcycle_failed`). Qwen2-MoE is not a target: its extra shared expert would change the
  outputs.
- `scratch`: builds a Llama-style decoder from the blueprint, with weights seeded by the
  recipe; for `family: moe`, a Mixtral-style one, in which every layer's MLP is
  `moe.experts` MLPs of the blueprint's size and each token is sent to `moe.top_k` of
  them. `blueprint.moe.params.router_aux_loss_coef` (default 0.001) weights the loss term
  that keeps the load balanced. `base`: loads a checkpoint directory in the `transformers` layout. A later stage
  loads the previous stage's export the same way, so LoRA can follow full training.
- A tokenizer is identified by the SHA-256 of its `tokenizer.json`.
- A local checkpoint's revision is the first 40 hex characters of the content hash of its
  directory, so any edit is a different revision (`P2`, `P5`). Files in a folder whose
  name starts with a dot (a download tool's `.cache`, a `.git`) are not part of it. Its
  licence is read from the model card's front matter: `license: other` with a
  `license_name` is `LicenseRef-<name>`; none means `UNKNOWN`, which no allow-list
  accepts (`P7`).
- Precision: with `full`, a checkpoint's weights are widened to 32 bits before they are
  trained (a step is too small to survive in the 16 bits most released checkpoints are
  stored in), and the result is written in 32. Weights that stay frozen keep the
  precision they are stored in: the base under LoRA, and everything but the routers and
  experts with `trainable: experts` (§3.5). The stage parameter `autocast` (`off`,
  default, or `bf16`) makes the forward pass of a training step compute in 16 bits where
  that is safe; weights, gradients and optimizer state are unchanged by it, a router's
  choice of expert is never computed in less than 32 bits, and evaluation does not use
  it. It is in the rendered configuration only when it is on.
- Nothing is downloaded unless the backend is created with `hub=True`. Then a checkpoint
  that is not local is fetched from the Hugging Face Hub at the pinned commit.
- `B11` Only installed code runs. `transformers` can replace layers of a loaded model with
  compiled kernels fetched from the Hub at run time; the backend switches that off, and
  the rendered configuration says so (`hub_kernels: false`). The LLaMA-Factory backend
  also switches off the kernels PyTorch compiles on first use on a GPU
  (`TORCH_DISABLE_NATIVE_JIT=1`): they need a C compiler, and without one the first step
  of training fails.
- Text records are encoded with the tokenizer's own special-token rules. Conversations use
  the tokenizer's chat template when it has one, and plain `role: content` lines
  otherwise; the rendered configuration says which.
- An exported checkpoint is self-contained (a LoRA adapter is merged into its base) and
  carries no licence unless one is given.
- The learning rate is a pure function of the step, so a resumed run needs no scheduler
  state. `eval_loss` is the mean negative log-likelihood per predicted token.
- MoE (`S6`): the expert load is counted from the router's choices for every real token
  (padding is not counted), per layer. Evaluation also reports `router_entropy`: how
  evenly the least balanced layer spread the held-out tokens (1.0 is perfectly even),
  which an exit gate can put a floor under. The training loss of an MoE model includes
  its load-balancing term; `eval_loss` does not. The router is read through the model's
  `output_router_logits`, which Mixtral and Qwen2-MoE models have; an MoE checkpoint
  without it is refused (`unsupported_stage`). With LoRA the router itself is not
  trained unless `lora_targets` names it.

### 12.2 The LLaMA-Factory backend

[LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) (Apache-2.0) is a widely used
fine-tuning engine. It is a dependency of this project, so installing the project installs
it together with what it needs, and `bitsandbytes`, which it uses for QLoRA. The backend
starts it as a separate program through its own command line, by default with the Python
that is running, and never imports it: a run that dies or is stopped cannot take the core
with it, and a LLaMA-Factory installed elsewhere can be named instead. The library
versions in use are therefore the ones LLaMA-Factory allows, and the reference backend is
tested on those too.

- Runs `pretrain`, `sft`, `dpo`, `kto` and `reward_model` stages on dense models with full
  training, LoRA or QLoRA, from a local checkpoint directory or from the export of the
  stage before. It does not build a model from a blueprint: the first stage of a `scratch`
  recipe belongs to a backend that does, and later stages can run here.
- `B12` The engine runs ahead of the core, so what counts is what has been reported. The
  backend follows the engine's per-step loss log and reports each step in order, and a
  checkpoint only once training has moved past it. When the core stops a run, the engine
  is stopped and every checkpoint it wrote unreported is deleted.
- `B13` Data order is the core's (`D1`). Each launch is given one file holding the records
  of every remaining step in order, and the engine is told not to shuffle or pack. A
  record the stage kind cannot use is refused, never skipped, because a skipped record
  would move every later one to a different step (code `unsupported_record`). Each stage
  kind takes one kind of record (§5): `pretrain` text; `sft` conversations of an optional
  system message followed by alternating user and assistant turns; `dpo` and
  `reward_model` preferences; `kto` feedback.
- `B14` A run resumed after a crash continues inside the engine's own checkpoint, with its
  optimizer and schedule state. A rollback (`B4`) starts the engine again from the last
  good checkpoint's weights at the lower learning rate, with a fresh optimizer, and the
  schedule runs again over the steps that remain.
- `B15` The engine is run offline, on one device, and only on local checkpoints. Stage
  `params.extra` passes any other LLaMA-Factory setting through as written, but may not
  change a setting the backend controls (data, order, steps, checkpoints, output).
- `B16` A `dpo` or `kto` stage is measured against the model the stage started from, in
  training and in evaluation. Left alone the engine uses whatever it was last started on:
  after a rollback of a fully trained model that is a checkpoint, and in an evaluation it
  is the model being evaluated, so every model would score the same. `eval_loss` is then
  the stage's own loss, which at the starting point is a constant (ln 2 for DPO), and
  `eval_accuracy` is the share of held-out pairs in which the chosen reply comes out
  ahead. `params.pref_loss` selects the DPO variant (`sigmoid`, `hinge`, `ipo`,
  `kto_pair`, `orpo`, `simpo`) and `params.pref_beta` its strength.
- `B17` A `reward_model` stage produces a scorer: a model with a value head. Its export is
  the whole model with the value head beside it (`value_head.safetensors`), and its
  `eval_accuracy` is the share of held-out pairs it ranks correctly. No stage can start
  from it (`C7`; the backend also refuses one it is handed, `unsupported_stage`), so in a
  recipe it is a branch: the stage after it names the stage it carries on from.
- PPO is not mapped. LLaMA-Factory 0.9.5 refuses to run it unless TRL is 0.9.6 or older,
  while LLaMA-Factory itself requires TRL 0.18 or newer, so it cannot run in any
  environment LLaMA-Factory installs into. When it can, the reward model it uses will be
  pinned like a judge (§10.1).
- Training tokens are counted from record content with the pinned tokenizer, without the
  chat format's own tokens; a preference counts both replies. `eval_loss` for text and
  conversations is the engine trainer's: the mean over batches of each batch's loss per
  predicted token.
- A LoRA or QLoRA export is merged by the engine into the full-precision base.
- A pairwise loss falls towards zero as training succeeds, so a loss-spike factor (§9)
  that suits language modelling can be too strict for a `reward_model` stage.

**Tried against the real engine.** With LLaMA-Factory 0.9.5 on a CPU and models of two
and four layers: `sft` stages with LoRA, with QLoRA (`bitsandbytes` 0.51) and with full
training, a `pretrain` stage with LoRA, `dpo` and `reward_model` stages with LoRA and with
full training, and a `kto` stage with LoRA, were each trained, evaluated, promoted and
exported; a run resumed from the engine's checkpoint reproduced the losses of an unbroken
run exactly; a rollback restarted from the right weights at half the learning rate; and a
run stopped part-way left no engine process and only the checkpoints that had been
reported. The engine was the one installed with the project, on Python 3.12, and it
installs and starts on Python 3.14. `scripts/llamafactory_check.py` repeats all of this on
any machine. On a CUDA GPU (GTX 1080 Ti, PyTorch 2.14.1) the first attempt failed at the
first training step for want of a C compiler, which led to the switch in `B11`; a run
with that switch has not been made yet. Not tried: `bf16` (the engine refuses it on a
CPU), a real-size model, other versions of LLaMA-Factory. The automated tests use a stand-in for the
engine's command line, so they do not catch a change in LLaMA-Factory itself.

Limits: one device; no probe of peak memory (the engine does not report it); a training
file holds every remaining step, so several epochs repeat the data on disk; no PPO.

| Use | Candidate | Licence | State |
|---|---|---|---|
| CI, small runs, from scratch, MoE | reference backend (`transformers` + PEFT) | Apache-2.0 | implemented (§12.1) |
| base adaptation, QLoRA, preference stages, real-size models | LLaMA-Factory | Apache-2.0 | implemented (§12.2) |
| base adaptation, post-training | Axolotl | Apache-2.0 | not started |
| Olmo post-training | open-instruct | Apache-2.0 | not started |
| scratch, heavy pretraining, MoE | Olmo-core | Apache-2.0 | not started |
| scratch, heavy pretraining, MoE | TorchTitan | BSD-3-Clause | not started |

Not yet verified: whether Olmo-core is suitable for adapting a released checkpoint, or
only for pretraining. This spec assumes pretraining only.

## 13. Decisions

Settled on 2026-12-20. Each records what was decided and whether it is in the code yet.

| # | Question | Decision | In the code |
|---|---|---|---|
| 1 | Name and licence | `llmframework`, organisation `open-model-recipe`, Apache-2.0 | yes |
| 2 | PDF extractor | `pypdf` (BSD-3-Clause), optional. PyMuPDF is ruled out: AGPL-3.0 | yes |
| 3 | Shard format | Uncompressed JSONL is the form every hash is defined over. zstd may be added as a storage encoding only. No Parquet: its bytes vary between library versions | yes (JSONL) |
| 4 | Verification cost | Every shard is hashed in full at ingestion and before a release promotion. For ordinary runs, bytes are verified as they are read, and a cached attestation may skip the up-front pass | full verification only; verify-while-reading and attestations need a backend |
| 5 | Unverified rewards | Strictly rejected (`R1`). Bounded shaping may be revisited once an RL backend exists, only as a separate capped channel that never counts toward a gate | yes |
| 6 | Hardware table | None is maintained. Calibrations (§4.5) are the source and may be shared; a hand-entered FLOP/s figure is an unverified fallback | yes |
| 7 | What "upscaling" covers | MoE upcycling and depth up-scaling. Width expansion and model merging are out of scope for v1 | validated only; applying a transform needs a backend |
| 8 | Legacy `.doc` | Rejected with `needs_conversion` (`I10`) | yes |
| 9 | Budget check | A recommendation must fit the expected GPU-hours; it warns when the upper bound does not (`E18`); the budget is a hard stop at run time (`S5`) | yes; the stop is enforced by whatever runs the training |
| 10 | Unknown recipe fields | Rejected (`P17`) | yes |
| 11 | Described but unimplemented features | Rejected by name (`P18`); today that is `tokenizer_extension` | yes |
| 12 | Stage guardrails and exit gates | Checked in every recipe; the abort policy is the default guardrail; an exit gate is required (`C5`) | yes |
| 13 | Token counts | A census beside the manifest, per tokenizer, with a labelled approximation as fallback (`T1`–`T4`) | yes |
| 14 | Licence identifiers | SPDX ids, `LicenseRef-*`, or `UNKNOWN` (`M7`) | yes |
| 15 | First backend | The reference adapter (`transformers` + PEFT), training a tiny model on a CPU in CI, before any real backend | yes (§12.1) |

The router-collapse guardrail that §3.1 makes mandatory for `moe_upcycle` is enforced for
every MoE model by `S6`.
