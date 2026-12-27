# Walkthroughs: one for each way of training

Every walkthrough is the same three commands, after
[installing](../README.md#install) once. Only what is in your files changes.

| Step | Command | What it does |
|---|---|---|
| 1 | `convert` | Turns your raw files into training data, once for each set of files |
| 2 | `recipe` | Writes `recipe.yaml`: what to train, on what, and what the result must pass. It reads everything it needs from the converted data and the model |
| 3 | `train` | Checks everything, trains, judges the result, and writes the model |

Each walkthrough shows the recipe that `recipe` writes, so you can see what it decided
and what there is to change. The ids in it are yours; the number of steps between
checkpoints depends on how much data you have.

Pick the walkthrough that matches what you have:

| You have | Walkthrough |
|---|---|
| Example conversations, and a model to adapt | [1. Adapt a model to your conversations](#1-adapt-a-model-to-your-conversations) |
| The same, but the model does not fit in your GPU's memory | [2. The same with less memory](#2-the-same-with-less-memory-qlora) |
| Documents the model should know | [3. Teach a model your documents, then your conversations](#3-teach-a-model-your-documents-then-your-conversations) |
| Pairs of better and worse answers, or thumbs-up and thumbs-down ratings | [4. Improve a model from preferences](#4-improve-a-model-from-preferences) |
| A lot of text and no model | [5. Train a new model from scratch](#5-train-a-new-model-from-scratch) |
| Project Gutenberg books, the documentation of Git repositories, a Stack Overflow data dump | [8. Books, documentation and a question-and-answer site](#8-books-documentation-and-a-question-and-answer-site) |
| The wish for a mixture-of-experts (MoE) model | [6. Train an MoE model from scratch](#6-train-an-moe-model-from-scratch) or [7. Convert a model to MoE](#7-convert-a-model-to-moe) |
| The wish for a model with ternary weights and no attention | [9. Train a MatMul-free model](#9-train-a-matmul-free-model) |
| A model you want more capacity in, for little extra memory | [10. Add ternary experts to a model](#10-add-ternary-experts-to-a-model) |
| A model published as a GGUF file, to run and not to train | [Running a GGUF model with llama.cpp](#running-a-gguf-model-with-llamacpp) |

## How to run the commands

There are two ways. What you type after `llmframework` is the same in both.

**On your own machine**, after `python install.py` in a clone of the repository. Run the commands from your project folder:

```
python -m llmframework convert raw --license MIT --out data
```

**In a container**, with nothing installed but Docker. Build the image once, from a clone
of the repository:

```
docker build -t llmframework .
```

Then run the commands with your project folder mounted as `/work`:

```
docker run --rm --gpus all -v ${PWD}:/work llmframework convert raw --license MIT --out data
```

`${PWD}` is the current folder in PowerShell; in other shells write `"$PWD"`. Paths in a
command are inside your project folder. Leave out `--gpus all` on a machine with no NVIDIA
GPU. For a graphics card too old for current PyTorch (GTX 10-series and earlier),
build the image with an older PyTorch:

```
docker build -t llmframework --build-arg TORCH="torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126" .
```

The walkthroughs write commands the first way. In a container, replace
`python -m llmframework` with `docker run --rm --gpus all -v ${PWD}:/work llmframework`.

The image holds the code it was built from. After a `git pull`, either build it again,
or have the container use the code in your project folder by adding
`-e PYTHONPATH=/work/src` (when the project folder is the repository itself):

```
docker run --rm --gpus all -e PYTHONPATH=/work/src -v ${PWD}:/work llmframework <command>
```

Without one of the two, a command or option added since the image was built is refused
as "invalid choice" or "unrecognized arguments".

A model to adapt is a folder holding `config.json`, the weights and `tokenizer.json`. One
from the Hugging Face Hub is downloaded into such a folder with
`python -m huggingface_hub.cli.hf download <model name> --local-dir checkpoints/base-model`.

## Converting is the same command for every way of training

The `convert` command does not change with the kind of training. What matters is what is
in your files, because each kind of training stage reads one kind of record:

| Stage `kind` | A record is | A line of a `.jsonl` file looks like | Other files that work |
|---|---|---|---|
| `pretrain` | plain text | `{"text": "Any text at all."}` | `.txt`, `.md`, `.html`, `.pdf`, `.docx`: the text of each file, split into records. Project Gutenberg books (`--format gutenberg`) and the documentation of Git repositories (`--format docs`) |
| `sft` | a conversation | `{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}` | Alpaca, ShareGPT and OpenAI files, and a Stack Exchange data dump: add `--format` |
| `dpo`, `reward_model` | a prompt with a better and a worse reply | `{"messages": [{"role": "user", "content": "Hi"}], "chosen": "Hello, how can I help?", "rejected": "What?"}` | the same layouts, with `chosen` and `rejected`; a Stack Exchange data dump with `--set records=preferences` |
| `kto` | a conversation whose last reply is rated | `{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}], "label": true}` | the same layouts, with `label` |

Books and other long documents are split into several records, because a stage cuts a
record to its `max_seq_len`. The size is `--max-chars`, by default 3000 characters, which
suits the `max_seq_len: 1024` these walkthroughs use: about 3 characters for each token.
For another context length, say so when converting (`--max-chars 12000` for 4096).

So a recipe with two kinds of stage needs two conversions, into two folders. Three things
are the same every time:

- Give the licence of the files with `--license` (for example `MIT`, `Apache-2.0`,
  `CC-BY-4.0`, or `LicenseRef-<name>` for your own terms).
- Convert a small held-out set the same way into its own folder. The model is judged on
  it and never trained on it.
- Each conversion prints a **manifest id**, the fingerprint of what it wrote. The recipe
  names its data by that id; `recipe` reads it from the folder, so you do not copy it.

## 1. Adapt a model to your conversations

The usual case, and often the only stage you need.

**You need:** conversations in `raw/chats.jsonl`, a few more in `raw-held-out/chats.jsonl`,
and a model in `checkpoints/base-model` (a folder with `config.json`, the weights and
`tokenizer.json`).

```
python -m llmframework convert raw/chats.jsonl --license MIT --out data
python -m llmframework convert raw-held-out/chats.jsonl --license MIT --out eval
python -m llmframework recipe --data data --eval eval --checkpoint my-org/base-model=checkpoints/base-model --name my-assistant --max-gpu-hours 4
```

For a ShareGPT file add `--format sharegpt` to the conversions; for an Alpaca file,
`--format alpaca`.

The last command writes `recipe.yaml`, and prints the `train` command to type:

```yaml
# recipe: adapt a model to your conversations
spec: 1
name: my-assistant
init:
  mode: base
  checkpoint: my-org/base-model
  revision: "<the model's revision>"
  tokenizer_sha256: "<the hash of its tokenizer>"
data:
  manifest: "<the manifest id of data>"
  licenses: [MIT, Apache-2.0]        # your data's licence, and the model's own
budget: {max_gpu_hours: 4}
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: sft
    kind: sft
    method: lora
    max_seq_len: 1024
    params: {batch_size: 4, epochs: 3, checkpoint_every: 100, learning_rate: 2.0e-4}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
```

```
python -m llmframework train recipe.yaml --data data --eval eval --out runs/my-assistant --checkpoint my-org/base-model=checkpoints/base-model
```

The finished model is in `runs/my-assistant/01-sft/export`: a complete model, with the
changes merged in, that loads like any other.

## 2. The same with less memory (QLoRA)

If the model does not fit in your GPU's memory with `lora`, add `--method qlora` to the
`recipe` command of walkthrough 1, or change one line of the recipe it wrote. Everything
else stays the same:

```yaml
    method: qlora
```

QLoRA holds the model in 4-bit while training, which takes about a quarter of the memory
for the weights. It needs a GPU.

## 3. Teach a model your documents, then your conversations

Two stages: `pretrain` on the documents, then `sft` on the conversations. Two kinds of
record, so two conversions (four with the held-out sets).

**You need:** documents in `raw/docs/` (any mix of text, Markdown, HTML, PDF and Word
files: books and manuals are fine), conversations in `raw/chats.jsonl`, held-out files
for each, and a model.

```
python -m llmframework convert raw/docs --license CC-BY-4.0 --out data/docs
python -m llmframework convert raw-held-out/docs --license CC-BY-4.0 --out eval/docs
python -m llmframework convert raw/chats.jsonl --license MIT --out data/chats
python -m llmframework convert raw-held-out/chats.jsonl --license MIT --out eval/chats
python -m llmframework recipe --data data/docs --eval eval/docs --data data/chats --eval eval/chats --checkpoint my-org/base-model=checkpoints/base-model --name my-specialist --max-gpu-hours 12
```

The last command writes `recipe.yaml`, and prints the `train` command to type:

```yaml
# recipe: documents, then conversations
spec: 1
name: my-specialist
init:
  mode: base
  checkpoint: my-org/base-model
  revision: "<the model's revision>"
  tokenizer_sha256: "<the hash of its tokenizer>"
data:
  manifest: "<manifest id of data/docs>"
  licenses: [CC-BY-4.0, MIT, Apache-2.0]
budget: {max_gpu_hours: 12}
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: pretrain
    kind: pretrain
    method: lora
    max_seq_len: 1024
    params: {batch_size: 4, epochs: 1, checkpoint_every: 200, learning_rate: 1.0e-4}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
  - name: sft
    kind: sft
    method: lora
    max_seq_len: 1024
    data: {manifest: "<manifest id of data/chats>"}     # this stage's own data
    params: {batch_size: 4, epochs: 3, checkpoint_every: 100, learning_rate: 2.0e-4}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
```

`train` is given each data folder, with its held-out folder after it:

```
python -m llmframework train recipe.yaml --data data/docs --eval eval/docs --data data/chats --eval eval/chats --out runs/my-specialist --checkpoint my-org/base-model=checkpoints/base-model
```

The second stage starts from the model the first one produced. The finished model is in
`runs/my-specialist/02-sft/export`.

## 4. Improve a model from preferences

After a model can answer, preference data shifts which answers it gives. Use `dpo` if you
have pairs of a better and a worse reply to the same prompt, or `kto` if you have single
replies rated good or bad. Both run on LLaMA-Factory.

**You need:** conversations as in walkthrough 1, and preference pairs in
`raw/pairs.jsonl` (see the table above for what a line looks like), with held-out files
for each.

```
python -m llmframework convert raw/chats.jsonl --license MIT --out data/chats
python -m llmframework convert raw-held-out/chats.jsonl --license MIT --out eval/chats
python -m llmframework convert raw/pairs.jsonl --license MIT --out data/pairs
python -m llmframework convert raw-held-out/pairs.jsonl --license MIT --out eval/pairs
python -m llmframework recipe --data data/chats --eval eval/chats --data data/pairs --eval eval/pairs --checkpoint my-org/base-model=checkpoints/base-model --name my-assistant-preferred --max-gpu-hours 8
```

The last command writes `recipe.yaml`, and prints the `train` command to type:

```yaml
# recipe: conversations, then preferences
spec: 1
name: my-assistant-preferred
init:
  mode: base
  checkpoint: my-org/base-model
  revision: "<the model's revision>"
  tokenizer_sha256: "<the hash of its tokenizer>"
data:
  manifest: "<manifest id of data/chats>"
  licenses: [MIT, Apache-2.0]
budget: {max_gpu_hours: 8}
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: sft
    kind: sft
    method: lora
    max_seq_len: 1024
    params: {batch_size: 4, epochs: 3, checkpoint_every: 100, learning_rate: 2.0e-4}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
  - name: dpo
    kind: dpo
    method: lora
    max_seq_len: 1024
    data: {manifest: "<manifest id of data/pairs>"}
    params: {batch_size: 2, epochs: 2, checkpoint_every: 100, learning_rate: 5.0e-5}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
      - {metric: eval_accuracy, higher_is_better: true, floor: 0.6}
```

```
python -m llmframework train recipe.yaml --data data/chats --eval eval/chats --data data/pairs --eval eval/pairs --out runs/my-assistant-preferred --checkpoint my-org/base-model=checkpoints/base-model
```

`eval_accuracy` is the share of held-out pairs in which the model now prefers the better
reply. A `dpo` stage reads two replies for each example, so its batch size is half that
of the `sft` stage here.

Variations, each a change to the `dpo` stage only:

- **Ratings in place of pairs:** `kind: kto`, with data whose records carry `label`. It
  reports no `eval_accuracy`, so leave that gate out.
- **ORPO or SimPO:** add `pref_loss: orpo` (or `simpo`) to the stage's `params`.
- **A scorer of answers as well:** add a stage with `kind: reward_model` on the pairs. It
  is a side branch, so the stage after it must say where it carries on from:
  `starts_from: sft`.

## 5. Train a new model from scratch

A new model needs a lot of text and a tokenizer. The tool does not make tokenizers: use
the `tokenizer.json` of an existing model whose vocabulary suits your text.

**You need:** text in `raw/text/`, held-out text, and `tokenizer/tokenizer.json`.

```
python -m llmframework convert raw/text --license CC-BY-4.0 --out data
python -m llmframework convert raw-held-out/text --license CC-BY-4.0 --out eval
python -m llmframework recipe --data data --eval eval --tokenizer tokenizer/tokenizer.json --name my-new-model --d-model 512 --n-layers 8 --n-heads 8
```

`--tokenizer` in place of `--checkpoint` is what makes it a new model. Its size is yours
to choose: `--d-model` is its width, `--n-layers` its depth, and they are written to the
recipe's blueprint. How large a model your data can support is a judgement the tool
does not make for you; [Estimating VRAM and GPU-hours](../README.md#estimating-vram-and-gpu-hours)
says what a size costs.

The last command writes `recipe.yaml`, and prints the `train` command to type:

```yaml
# recipe: a new model from scratch
spec: 1
name: my-new-model
init:
  mode: scratch
  tokenizer_sha256: "<the hash of its tokenizer>"
  seed: 1
  schedule: {warmup_steps: 500, peak_lr: 3.0e-4, decay: cosine}
  blueprint:
    family: dense
    vocab_size: 32000                # read from the tokenizer
    d_model: 512
    n_layers: 8
    n_heads: 8
    max_seq_len: 1024
data:
  manifest: "<the manifest id of data>"
  licenses: [CC-BY-4.0]
budget: {max_gpu_hours: 24}
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: pretrain
    kind: pretrain
    method: full
    max_seq_len: 1024
    params: {batch_size: 16, epochs: 1, checkpoint_every: 500}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
```

```
python -m llmframework train recipe.yaml --data data --eval eval --out runs/my-new-model --tokenizer tokenizer/tokenizer.json
```

A model from scratch is always trained with `method: full`. To teach it conversations
afterwards, add an `sft` stage as in walkthrough 3.

## 6. Train an MoE model from scratch

The same as walkthrough 5, with `--moe` and the number of experts. Three things in the
recipe change: the blueprint says `moe`, the abort policy sets `min_router_entropy`, and
the gate holds the experts to being used.

```
python -m llmframework recipe --data data --eval eval --tokenizer tokenizer/tokenizer.json --moe 8 --name my-new-moe
```

```yaml
# recipe: a mixture-of-experts model from scratch
spec: 1
name: my-new-moe
init:
  mode: scratch
  tokenizer_sha256: "<the hash of its tokenizer>"
  seed: 1
  schedule: {warmup_steps: 500, peak_lr: 3.0e-4, decay: cosine}
  blueprint:
    family: moe
    moe: {experts: 8, top_k: 2}      # 8 experts in every layer; each token goes to 2
    vocab_size: 32000
    d_model: 512
    n_layers: 8
    n_heads: 8
    max_seq_len: 1024
data:
  manifest: "<the manifest id of data>"
  licenses: [CC-BY-4.0]
budget: {max_gpu_hours: 24}
abort: {loss_spike_factor: 3.0, on_nan: rollback, min_router_entropy: 0.5}
stages:
  - name: pretrain
    kind: pretrain
    method: full
    max_seq_len: 1024
    params: {batch_size: 16, epochs: 1, checkpoint_every: 500}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
      - {metric: router_entropy, higher_is_better: true, floor: 0.6}
```

```
python -m llmframework train recipe.yaml --data data --eval eval --out runs/my-new-moe --tokenizer tokenizer/tokenizer.json
```

`min_router_entropy` is required for an MoE model: if the router starts sending nearly
everything to one expert, the run rolls back. With `experts: 8` the model holds eight
copies of every layer's feed-forward block, so it is several times the size of the dense
model with the same blueprint.

## 7. Convert a model to MoE

Turns a dense Llama or Mistral model into an MoE model, then trains it. The converted
model starts out giving exactly the answers the dense one gave, which the tool checks
before it trains anything; training then makes the experts differ.

**You need:** a dense Llama-style or Mistral-style model in `checkpoints/base-model`, and
training data as in walkthrough 3 (text) or walkthrough 1 (conversations).

```
python -m llmframework convert raw/docs --license CC-BY-4.0 --out data
python -m llmframework convert raw-held-out/docs --license CC-BY-4.0 --out eval
python -m llmframework recipe --data data --eval eval --checkpoint my-org/base-model=checkpoints/base-model --moe 4 --name my-model-as-moe
```

`--moe` with a checkpoint converts it. The last command writes `recipe.yaml`, and prints the `train` command to type:

```yaml
# recipe: convert a dense model to a mixture of experts
spec: 1
name: my-model-as-moe
init:
  mode: base
  checkpoint: my-org/base-model
  revision: "<the model's revision>"
  tokenizer_sha256: "<the hash of its tokenizer>"
  seed: 1
  transforms:
    - {kind: moe_upcycle, experts: 4, top_k: 2, acknowledge: architecture-change}
data:
  manifest: "<the manifest id of data>"
  licenses: [CC-BY-4.0, Apache-2.0]
budget: {max_gpu_hours: 24}
abort: {loss_spike_factor: 3.0, on_nan: rollback, min_router_entropy: 0.5}
stages:
  - name: pretrain
    kind: pretrain
    method: full                     # required for the first stage after converting
    max_seq_len: 1024
    params: {batch_size: 8, epochs: 1, checkpoint_every: 200, learning_rate: 5.0e-5}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
      - {metric: router_entropy, higher_is_better: true, floor: 0.6}
```

```
python -m llmframework train recipe.yaml --data data --eval eval --out runs/my-model-as-moe --checkpoint my-org/base-model=checkpoints/base-model
```

`acknowledge: architecture-change` is required: it is how the recipe says the change of
architecture is meant. The converted model is `experts` times the size of the dense one in
its feed-forward blocks, and the first stage trains all of it, so this needs far more
memory than adapting the dense model. Later stages can use `lora`.

## 8. Books, documentation and a question-and-answer site

Three collections, three stages: `pretrain` on Project Gutenberg books and the
documentation of Git repositories, `sft` on Stack Overflow questions with their best
answer, `dpo` on the same questions with a well voted and a poorly voted answer. The
README says [why this order](../README.md#from-the-data-you-have-to-the-stages).

**You need:** a model, and under `raw/`:

| Folder | Holds | How it gets there |
|---|---|---|
| `raw/gutenberg/` | `txt-files.tar` and `pg_catalog.csv` | Download both from Project Gutenberg into it. Nothing is unpacked |
| `raw/source_docs/` | A folder for each repository | `git clone` each one into it; the README shows a sparse checkout that fetches only the documentation |
| `raw/stackoverflow.com.7z` | The site's data dump, as downloaded | Nothing is unpacked; reading a `.7z` needs the 7-Zip program. Read the terms the dump was downloaded under first: they may not allow training a model |

(To use the most-starred repositories on GitHub in place of ones you clone, see
[the README](../README.md#the-most-starred-github-repositories): `fetch` downloads them,
keeps some aside and records each one's licence.)

For the held-out sets, move a few books and one repository to `raw-held-out/gutenberg/`
and `raw-held-out/source_docs/`. The Stack Overflow questions divide themselves:
`part=training` and `part=held_out` share no question.

The books and the documentation train one stage, so they are one conversion, from a list
of sources. `raw/library.json`, and the same file in `raw-held-out/`:

```json
[
  {"path": "gutenberg", "license": "LicenseRef-public-domain", "format": "gutenberg", "options": {"language": ["en"]}},
  {"path": "source_docs", "license": "LicenseRef-project-docs", "format": "docs"}
]
```

```
python -m llmframework convert --sources raw/library.json --out data/library
python -m llmframework convert --sources raw-held-out/library.json --out eval/library
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set part=training --set min_score=5 --set tags=python --out data/answers
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set part=held_out --set min_score=5 --set tags=python --out eval/answers
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set records=preferences --set part=training --set tags=python --out data/votes
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set records=preferences --set part=held_out --set tags=python --out eval/votes
python -m llmframework recipe --data data/library --eval eval/library --data data/answers --eval eval/answers --data data/votes --eval eval/votes --checkpoint my-org/base-model=checkpoints/base-model --name my-programmer --max-gpu-hours 48
```

Each conversion prints what it wrote and, under "Left out", what the options passed
over and why. `tags` and `min_score` decide how much of Stack Overflow you train on:
without `tags` it is millions of questions. Each reading of the whole `Posts.xml` takes
a long time, and there are four here; the command prints how far it is.

`recipe` puts the three folders in the order they train, whatever order they are named
in, and writes:

```yaml
# recipe: books and documentation, then answers, then votes
spec: 1
name: my-programmer
init:
  mode: base
  checkpoint: my-org/base-model
  revision: "<the model's revision>"
  tokenizer_sha256: "<the hash of its tokenizer>"
data:
  manifest: "<manifest id of data/library>"
  licenses: [LicenseRef-public-domain, LicenseRef-project-docs, CC-BY-SA-4.0, Apache-2.0]
budget: {max_gpu_hours: 48}
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: pretrain
    kind: pretrain
    method: lora
    max_seq_len: 1024
    params: {batch_size: 4, epochs: 1, checkpoint_every: 500, learning_rate: 1.0e-4}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
  - name: sft
    kind: sft
    method: lora
    max_seq_len: 1024
    data: {manifest: "<manifest id of data/answers>"}
    params: {batch_size: 4, epochs: 3, checkpoint_every: 500, learning_rate: 2.0e-4}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
  - name: dpo
    kind: dpo
    method: lora
    max_seq_len: 1024
    data: {manifest: "<manifest id of data/votes>"}
    params: {batch_size: 2, epochs: 2, checkpoint_every: 500, learning_rate: 5.0e-5}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
      - {metric: eval_accuracy, higher_is_better: true, floor: 0.6}
```

```
python -m llmframework train recipe.yaml --data data/library --eval eval/library --data data/answers --eval eval/answers --data data/votes --eval eval/votes --out runs/my-programmer --checkpoint my-org/base-model=checkpoints/base-model
```

Each stage starts from the model the one before it produced. The finished model is in
`runs/my-programmer/03-dpo/export`.

Things to adjust:

- **Long questions and answers.** Conversations are never split, so one longer than
  `max_seq_len` is cut. `train` says how many would be before it starts; raise
  `max_seq_len` on the `sft` and `dpo` stages if it is many.
- **Fewer passes.** With a great deal of data, lower `epochs` in the file: three passes
  over millions of questions is a long run.
- **Books and documentation as separate stages.** Convert them into two folders and give
  the recipe two `pretrain` stages, books first, so the documentation is what the model
  saw most recently.
- **From scratch.** With no model to adapt, give `recipe` a `--tokenizer` in place of
  `--checkpoint`, as in walkthrough 5: the first stage is then trained in full.

## 9. Train a MatMul-free model

A [MatMul-free model](../README.md#matmul-free-models) has weights of three values
(-1, 0 and 1) and a recurrent unit where other models have attention. It is trained from
scratch as in walkthrough 5, with `--matmulfree`.

**You need:** text in `raw/text/`, held-out text, and `tokenizer/tokenizer.json`.

```
python -m llmframework convert raw/text --license CC-BY-4.0 --out data
python -m llmframework convert raw-held-out/text --license CC-BY-4.0 --out eval
python -m llmframework recipe --data data --eval eval --tokenizer tokenizer/tokenizer.json --matmulfree --name my-matmulfree-model --d-model 512 --n-layers 8
```

```yaml
# recipe: a MatMul-free model from scratch
spec: 1
name: my-matmulfree-model
init:
  mode: scratch
  tokenizer_sha256: "<the hash of its tokenizer>"
  seed: 1
  schedule: {warmup_steps: 500, peak_lr: 4.0e-3, decay: cosine}
  blueprint:
    family: matmulfree
    vocab_size: 32000
    d_model: 512
    n_layers: 8
    n_heads: 1                       # the model has no attention, so nothing uses this
    max_seq_len: 1024
data:
  manifest: "<the manifest id of data>"
  licenses: [CC-BY-4.0]
budget: {max_gpu_hours: 24}
abort: {loss_spike_factor: 3.0, on_nan: rollback}
stages:
  - name: pretrain
    kind: pretrain
    method: full
    max_seq_len: 1024
    params: {batch_size: 16, epochs: 1, checkpoint_every: 500}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
```

```
python -m llmframework train recipe.yaml --data data --eval eval --out runs/my-matmulfree-model --tokenizer tokenizer/tokenizer.json
```

What differs from walkthrough 5:

- **The learning rate is more than ten times higher.** A step too small to move a weight
  past a rounding point changes nothing, so these models are trained with large steps.
  `4.0e-3` is what the model's authors used for their smallest model.
- **Every stage is `full`.** There is no LoRA or QLoRA for this model, here or in a later
  stage: give `recipe` conversations as well and its `sft` stage is `full` too.
- **Text and conversations only.** Preference and feedback stages (`dpo`, `kto`) are not
  available for it.
- **Two pieces of code can train it**, and the faster one is used where it works: see
  [MatMul-free models](../README.md#matmul-free-models). The file
  `pretrain.reference.json` in the run's folder says which one trained yours, and why.

To adapt a released MatMul-free model instead, give `recipe` its folder with
`--checkpoint`, as in walkthrough 1: it is recognised, and its stages are written as `full`.

## 10. Add ternary experts to a model

The model you start from keeps everything it has, as it is. Every layer gets a router and
four experts beside its own MLP, with weights of three values (-1, 0 and 1), and only
those are trained. The finished model is then packed for running, with the experts stored
as two bits a weight. [Ternary experts](../README.md#ternary-experts) says what this is
and what it costs.

The example is Qwen2.5-Coder-3B, trained on Stack Overflow's answers. Any model the
README lists works the same way, with any converted data.

**You need:** the Stack Overflow data dump in `raw/stackoverflow.com.7z`
([what the README says about it](../README.md#stack-overflow-and-other-stack-exchange-sites)),
about 7 GB of disk for the model, and a great deal of GPU memory: see the table below
before you start.

**1. Download the model** into a folder. Nothing in this project downloads a model by
itself; the tool that does is installed with it:

```
python -m huggingface_hub.cli.hf download Qwen/Qwen2.5-Coder-3B --local-dir checkpoints/Qwen2.5-Coder-3B
```

This is the Hugging Face Hub's `hf` command, run through Python: typed as `hf download ...`
it works only where Python's scripts folder is on the `PATH`, and otherwise the shell
says that `hf` is not recognized.

In a container: `docker run --rm -v ${PWD}:/work --entrypoint hf llmframework download Qwen/Qwen2.5-Coder-3B --local-dir checkpoints/Qwen2.5-Coder-3B`.

To see what was downloaded as a recipe will pin it (its revision, its tokenizer, its
licence):

```
python -m llmframework describe checkpoints/Qwen2.5-Coder-3B --name Qwen/Qwen2.5-Coder-3B
```

In a container:

```
docker run --rm -v ${PWD}:/work llmframework describe checkpoints/Qwen2.5-Coder-3B --name Qwen/Qwen2.5-Coder-3B
```

**Only upcycling, with no data.** If all you want is the model with its experts in
place, one command writes it straight from the checkpoint, with no data, no training and
no GPU. A second loads it in the terminal to try it, and you can stop here:

```
python -m llmframework upcycle checkpoints/Qwen2.5-Coder-3B --experts 4 --pack --out checkpoints/Qwen2.5-Coder-3B-experts-packed
python -m llmframework generate checkpoints/Qwen2.5-Coder-3B-experts-packed
```

`upcycle` takes a few minutes and says what the model's weights take. `generate` says
where it loaded the model (the GPU, if PyTorch can use one) and in what precision, then
continues each prompt you type, as plain text, until an empty line: give it the start of
some code. For one prompt, add `--prompt "def fibonacci(n):" --max-new-tokens 100`.

In a container, `generate` needs `-it` so that you can type, and `--gpus all` to use the
GPU, as `train` does. The container commands in this walkthrough are for an image built
from the code you have; after a `git pull`, see
[how to run the commands](#how-to-run-the-commands).

```
docker run --rm -v ${PWD}:/work llmframework upcycle checkpoints/Qwen2.5-Coder-3B --experts 4 --pack --out checkpoints/Qwen2.5-Coder-3B-experts-packed
docker run --rm -it --gpus all -v ${PWD}:/work llmframework generate checkpoints/Qwen2.5-Coder-3B-experts-packed
```

That is a packed model, for running: 8.6 GB for the 3B model, 4.2 GB for the 1.5B one.
On a GPU with less than 16 GB, add `--precision float16` to `generate` for the 3B model:
a card without `bfloat16` arithmetic of its own runs the model in 32 bits otherwise,
which is about 15 GB. If it still does not fit, upcycle with `--experts 2`.
Its experts are untrained and start at zero, so it answers exactly as the model you gave
it does; what the experts are for is only learned from data, which is the rest of this
walkthrough. Without `--pack` the experts are written so that they can be trained later,
and `--layers last:3` gives them to the last three layers only: see
[upcycling without training](../README.md#upcycling-without-training).

**2. Convert the data**, once for training and once for the questions held out to judge
the result:

```
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --set part=training --out data/answers
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --set part=held_out --out eval/answers
```

In a container:

```
docker run --rm -v ${PWD}:/work llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --set part=training --out data/answers
docker run --rm -v ${PWD}:/work llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --set part=held_out --out eval/answers
```

Each conversion reads the dump twice, which for Stack Overflow's (about 60 million
posts) takes hours. It prints how far it is; nothing appears in the folder until the
second reading. With `min_score=5` a full dump gave about 2.6 million records here.

**If you converted every question**, with no `part`, the training data is the first
command below, and the held-out set that goes with it is the second:

```
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --out data/answers
python -m llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --set part=held_out --set held_out_every=1000 --out eval/answers
```

In a container:

```
docker run --rm -v ${PWD}:/work llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --out data/answers
docker run --rm -v ${PWD}:/work llmframework convert raw/stackoverflow.com.7z --format stackexchange --license CC-BY-SA-4.0 --set min_score=5 --set part=held_out --set held_out_every=1000 --out eval/answers
```

- The held-out questions are then in the training data too, so the result is judged on
  questions it was trained on and scores better than it should. That is enough to try
  the run; to judge a model, convert the training data with `part=training` as above.
- `held_out_every=1000` keeps one question in a thousand in place of one in a hundred:
  about 2,600 records, not 26,000. A stage reads the whole held-out set twice, before
  and after training, so a smaller one saves time on a slow GPU. It can be used with
  the `part=training` conversion above as it is: the two still share no question.
- Without `--eval`, `train` runs but its stage ends as `blocked`, not `promoted`, and
  nothing is exported: a held-out set is what a result is promoted on.
- If a conversion ends with "the shards are written, but one could not be read back",
  nothing has to be converted again: see
  [If it does not run](../README.md#if-it-does-not-run).

**3. Write the recipe:**

```
python -m llmframework recipe --data data/answers --eval eval/answers --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B --ternary-experts 4 --name qwen-coder-3b-experts
```

In a container:

```
docker run --rm -v ${PWD}:/work llmframework recipe --data data/answers --eval eval/answers --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B --ternary-experts 4 --name qwen-coder-3b-experts
```

```yaml
# recipe: add ternary experts to Qwen2.5-Coder-3B, and train them
spec: 1
name: qwen-coder-3b-experts
init:
  mode: base
  checkpoint: Qwen/Qwen2.5-Coder-3B
  revision: "<the model's revision>"
  tokenizer_sha256: "<the hash of its tokenizer>"
  seed: 1                            # the routers are new: their starting weights come from this
  transforms:
    - {kind: ternary_experts, experts: 4, top_k: 1, init: copy, acknowledge: architecture-change}
data:
  manifest: "<the manifest id of data/answers>"
  licenses: [CC-BY-SA-4.0, LicenseRef-qwen-research]   # the data's licence, and the model's own
budget: {max_gpu_hours: 24}
abort: {loss_spike_factor: 3.0, on_nan: rollback, min_router_entropy: 0.5}
stages:
  - name: sft
    kind: sft
    method: full
    max_seq_len: 1024
    params: {batch_size: 4, epochs: 3, checkpoint_every: 250, learning_rate: 1.0e-4, trainable: experts}
    exit_gate:
      - {metric: eval_loss, higher_is_better: false, max_regression: 0.0}
      - {metric: router_entropy, higher_is_better: true, floor: 0.6}
```

**4. Train, then pack:**

```
python -m llmframework train recipe.yaml --data data/answers --eval eval/answers --out runs/qwen-coder-3b-experts --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B
python -m llmframework pack runs/qwen-coder-3b-experts/01-sft/export --out packed/qwen-coder-3b-experts
```

In a container:

```
docker run --rm --gpus all -v ${PWD}:/work llmframework train recipe.yaml --data data/answers --eval eval/answers --out runs/qwen-coder-3b-experts --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B
docker run --rm -v ${PWD}:/work llmframework pack runs/qwen-coder-3b-experts/01-sft/export --out packed/qwen-coder-3b-experts
```

**5. Try it** in the terminal:

```
python -m llmframework generate packed/qwen-coder-3b-experts
```

In a container:

```
docker run --rm -it --gpus all -v ${PWD}:/work llmframework generate packed/qwen-coder-3b-experts
```

**What it needs.** Training holds, for every weight of every expert, the weight, its
gradient and two values of the optimizer, each in 32 bits: 16 bytes a weight, and four
experts in every layer are four times the weights of all the model's MLPs. The model's
own weights are frozen and stay in the 16 bits they are stored in.

| Model | Licence | Download | To train four experts in every layer | The packed model |
|---|---|---|---|---|
| `Qwen/Qwen2.5-Coder-0.5B` | Apache-2.0 | 1.0 GB | about 21 GB | 1.3 GB |
| `Qwen/Qwen2.5-Coder-1.5B` | Apache-2.0 | 3.1 GB | about 77 GB | 4.2 GB |
| `Qwen/Qwen2.5-Coder-3B` | Qwen research licence | 6.2 GB | about 162 GB | 8.6 GB |

The training figures are weights, gradients and optimizer alone; what a step holds while
it computes comes on top, and grows with the batch and the context length. They are
arithmetic from the models' published sizes: none of these runs has been made. The 3B
model does not fit one GPU in common use, the 1.5B model needs an 80 GB one, and none of
the three fits an 11 GB card. Fewer experts cost in proportion (`--ternary-experts 2`
halves the training figure, less the model itself), and so do fewer layers:
`--expert-layers last:3` gives experts to the last three layers only.

**On an 11 GB GPU**, four experts in every layer do not fit, so fewer experts go to
fewer layers, and steps 3 to 5 become the commands below. Convert the data as in step 2.

```
python -m llmframework recipe --data data/answers --eval eval/answers --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B --ternary-experts 2 --expert-layers last:1 --batch-size 1 --max-seq-len 512 --name qwen-coder-3b-experts --out recipe-11gb.yaml
```

In a container:

```
docker run --rm -v ${PWD}:/work llmframework recipe --data data/answers --eval eval/answers --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B --ternary-experts 2 --expert-layers last:1 --batch-size 1 --max-seq-len 512 --name qwen-coder-3b-experts --out recipe-11gb.yaml
```

Open `recipe-11gb.yaml` and add two settings to the stage's `params`, inside its braces:

```
    params: {batch_size: 1, epochs: 3, checkpoint_every: 500, learning_rate: 0.0001, trainable: experts, autocast: bf16, max_steps: 2000}
```

- `autocast: bf16` computes a step in 16 bits where that is safe, which halves what a
  step holds.
- `max_steps: 2000` ends the stage after that many steps. Without it the stage is three
  passes over the data, which for millions of records at one a step is millions of
  steps. Start small to see how fast your GPU is, then raise it.

Then train, pack and try the result:

```
python -m llmframework train recipe-11gb.yaml --data data/answers --eval eval/answers --out runs/qwen-coder-3b-experts --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B
python -m llmframework pack runs/qwen-coder-3b-experts/01-sft/export --out packed/qwen-coder-3b-experts
python -m llmframework generate packed/qwen-coder-3b-experts --precision float16
```

In a container:

```
docker run --rm --gpus all -v ${PWD}:/work llmframework train recipe-11gb.yaml --data data/answers --eval eval/answers --out runs/qwen-coder-3b-experts --checkpoint Qwen/Qwen2.5-Coder-3B=checkpoints/Qwen2.5-Coder-3B
docker run --rm -v ${PWD}:/work llmframework pack runs/qwen-coder-3b-experts/01-sft/export --out packed/qwen-coder-3b-experts
docker run --rm -it --gpus all -v ${PWD}:/work llmframework generate packed/qwen-coder-3b-experts --precision float16
```

A run that was interrupted goes on with the same `train` command and `--resume`.

- **The 3B model is at the edge of such a card.** Two experts in one layer are about
  8.4 GB by arithmetic, before what a step holds, and this has not been run on one. If
  training stops for lack of memory, use the 1.5B model, where
  `--ternary-experts 2 --expert-layers last:3` is about 7 GB (`last:2` if that is still
  too much). The README has
  [what fits such a card](../README.md#ternary-experts-on-an-11-gb-gpu) for each size.
- **There is an export to pack only if the stage is promoted**: the held-out loss must
  be no worse after training than before. A stage that ends as `blocked` keeps its
  checkpoints in the run folder.

**The same with Qwen2.5-Coder-1.5B:** write `Qwen2.5-Coder-1.5B` wherever these commands
say `Qwen2.5-Coder-3B` (the download, `describe`, and both `--checkpoint` options), and
choose your own `--name` and `--out`. Its licence is Apache-2.0, which the recipe then
lists in place of `LicenseRef-qwen-research`.

What to know:

- **The model's licence.** Qwen2.5-Coder-3B is under the Qwen research licence, not an
  open-source one: read `checkpoints/Qwen2.5-Coder-3B/LICENSE` for what it allows before
  you train on it or share the result. Its model card says `license: other` and names
  the licence, which the recipe lists as `LicenseRef-qwen-research`. The 0.5B and 1.5B
  models are Apache-2.0.
- **`trainable: experts`** is what keeps the model's own weights as they were. Without
  it, `full` trains everything, in 32 bits: for the 3B model that is about 49 GB more.
- **`init: copy`** starts every expert as a copy of its layer's MLP, as the paper this
  follows does. The model is then not quite the model you started from until training
  has settled it: with little data, write `init: zero` in the file instead, and the
  model starts as exactly the one you gave it.
- **Less memory for a step:** add `autocast: bf16` to the stage's `params`. The step then
  computes in 16 bits where that is safe; the weights, gradients and optimizer stay in 32.
- **The model is now a mixture of experts**, so the recipe sets `min_router_entropy`
  and holds the routers to using their experts, as in walkthrough 6.
- **More data** is more `--data` folders (with an `--eval` for each): text for a
  `pretrain` stage, conversations for `sft`. Votes as preferences
  (`--set records=preferences`) make a `dpo` stage, which a model with experts cannot run.
- **`pack` is the last step**, and what makes the experts small: the trained model holds
  them in full precision. Keep the trained model: a packed one cannot be trained further.
  The packed model keeps the precision of the model's own weights (16 bits here).

## Running a GGUF model with llama.cpp

This is not a way of training, and none of it is done by this tool: it is here because
it is the answer to "how do I run a large model on a small GPU", which the walkthroughs
above are not.

**What a GGUF file is.** A finished model whose weights have been rounded to fewer bits
(quantized), in the format the program [llama.cpp](https://github.com/ggml-org/llama.cpp)
runs. Rounding needs no training and no data, and whoever publishes the file has already
done it: you download a file and run it. The fewer the bits, the smaller the file and
the lower the quality.

**What it has to do with this tool: nothing, in either direction.**

- This tool reads and writes safetensors. It does not read a GGUF file, so one cannot
  be given to `train`, `upcycle`, `pack` or `generate`, and it does not write one.
- A model with ternary experts (walkthrough 10) cannot be run by llama.cpp, which has no
  such layer. It runs with `generate`.
- Adding ternary experts never makes a model smaller: every weight the model had is
  kept, and the experts are added. `pack` makes the *experts* small. To run a model in
  less memory than its weights take, a quantized file is the way.

**1. Install llama.cpp.** On Windows:

```
winget install llama.cpp
```

Run it in an ordinary terminal, not one opened as administrator, then open a new
terminal so that its programs are found. For other systems, and for builds for a
particular GPU, see [its install guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md).

**2. Choose a file.** A repository of GGUF files holds one model at many sizes, named by
their bits: `Q4_K_M` is about four bits a weight, `Q8_0` eight. Its page says what each
needs. As an example, for `unsloth/Qwen4-35B-A3B-GGUF`, a 35-billion-weight
mixture-of-experts model, its publisher gave these in December 2026:

| File | Download | Memory, RAM and GPU together |
|---|---|---|
| `UD-IQ2_M` | 26.6 GB | 12 to 16 GB |
| `UD-Q3_K_XL` | 30.9 GB | 17 to 19 GB |
| `UD-IQ4_XS` | 32.0 GB | 21 to 25 GB |
| `UD-Q4_K_M` | 35.2 GB | 21 to 25 GB |
| `UD-Q5_K_S` | 41.3 GB | 26 to 28 GB |

A model does not have to fit in the GPU: what does not fit stays in RAM and runs on
the CPU, more slowly. A mixture-of-experts model suits this, because only a small part
of it is used for each token. These figures are the publisher's, not measured here.

**3. Run it.** `-hf` names the repository and the file, and downloads it the first time
into the Hugging Face cache in your home folder (`.cache/huggingface`), which needs that
much free space:

```
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

Then open `http://localhost:8080` in a browser to talk to it. A model's page usually
gives options to add for that model; for this one its publisher gave

```
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

**On a GPU smaller than the model, add `--cpu-moe`.** llama.cpp puts as much of a model
on the GPU as it judges will fit, and for this model on an 11 GB GPU it judged too
much: loading stopped with `unable to allocate Vulkan0 buffer`. `--cpu-moe` keeps the
experts of a mixture-of-experts model, which are most of it, in RAM, and puts the rest
on the GPU:

```
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --cpu-moe --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

That is how this file was loaded on an 11 GB GPU with 32 GB of RAM. If the GPU then has
memory to spare, `--n-cpu-moe N` in its place keeps the experts of only the first `N`
layers in RAM (this model has 40): lower `N` until it no longer fits. For a model that
is not a mixture of experts, `-ngl N` is the number of layers put on the GPU.

**If it does not run:**

| What you see | Cause | What to do |
|---|---|---|
| "The requested operation is not permitted from an administrator context" from `winget` | The terminal was opened as administrator, and the package installs for one user | Run the command in an ordinary terminal |
| `llama-server` is not recognized | The terminal was open before the install finished, or the install made no shortcut | Open a new terminal. If it is still not found, `winget list llama.cpp` says whether it is installed; if it is, uninstall it (`winget uninstall llama.cpp`) and install it again from an ordinary terminal |
| The model is refused as unknown, or fails to load | The llama.cpp you have is older than the model. A new model often needs a build from after its release | Update it (`winget upgrade llama.cpp`), or take a newer build from llama.cpp's releases |
| Loading stops with `ErrorOutOfDeviceMemory` or `unable to allocate Vulkan0 buffer` (another build names its own backend, such as `CUDA0`) | More of the model was put on the GPU than its memory holds | Add `--cpu-moe` for a mixture-of-experts model, or `-ngl N` with fewer layers, as above. Close other programs that use the GPU. `-ngl 0` runs on the CPU alone, which is slow but shows whether the model loads at all |
| It stops for lack of memory, or the machine becomes very slow | The file needs more memory than is free | Close what else holds memory (a container engine such as Docker Desktop holds several GB), or choose a file with fewer bits |
| It runs, but slowly, and the GPU is idle | The build you have does not use your GPU, or nothing was put on it | The first lines it prints name the GPU it found. If there is none, install a build for your GPU from the install guide. The build `winget` installs on Windows uses Vulkan, which NVIDIA, AMD and Intel GPUs all have |

## When a command stops with an error

Every error names what is wrong, with a code in square brackets. The ones people meet
first:

| Error | What it means | What to do |
|---|---|---|
| `output_not_empty` | The `--out` folder of `convert` already holds data | Choose a new folder, or delete the old one. A conversion is never written over |
| `manifest_mismatch` | The data given to `train` is not the data the recipe pins | Put the manifest id that `convert` printed for that folder in the recipe |
| `revision_mismatch`, `tokenizer_mismatch` | The checkpoint or tokenizer is not the one the recipe pins | Write the recipe again with `recipe`, or run `describe` and copy its values |
| `license_not_allowed` | The data's licence or the model's own is not on the recipe's `licenses` list | Add it, if you are allowed to train on it. A model folder with no model card has no licence: add a `README.md` that starts with `---`, `license: apache-2.0`, `---` (and write the recipe again) |
| `run_exists` | The `--out` folder of `train` already holds a run | Add `--resume` to continue it, or choose a new folder |
| `missing_router_guardrail` | An MoE recipe without `min_router_entropy` | Add it to `abort` |
| `checkpoint_not_found` | The recipe names a checkpoint `train` was not given | Add `--checkpoint NAME=FOLDER` |
| `no_gutenberg_markers`, `copyrighted` | A file in a Gutenberg folder is not a Project Gutenberg text, or its header says the book is in copyright | Nothing: it is left out, and the other books are converted |
| "Note: about N of M records ... will be cut" | Records are longer than the stage's `max_seq_len`, so the end of each would go unused | Convert again with the `--max-chars` the note gives, or raise `max_seq_len` |
| "needs a GPU ... add `precision: fp32`" | A LLaMA-Factory stage on a machine with no GPU | Add `precision: fp32` to that stage's `params` |

A stage that trains but ends `blocked` did not pass its exit gate: the model was not
better than where it started on the held-out set. The stage's folder has the record of
what happened.
