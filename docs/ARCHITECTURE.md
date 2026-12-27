# Architecture

How the code is laid out, and how a training backend plugs in. To use the tool, start with
the README; for the rules, see `SPEC.md`.

## Principle

A **core** that imports nothing outside the standard library owns every rule in the spec
(hashing, validation, estimation, data order, gates). **Adapters** at the edges do the
heavy work (extract a PDF, train a model) and can be swapped without touching the rules.
The core never imports a training library, so every contract test runs in seconds on a
laptop. The project as installed does have dependencies: LLaMA-Factory, the training
engine of one adapter, and through it PyTorch, `transformers` and PEFT.

```
                 ┌──────────────────────── core (pure Python) ─────────────────────────┐
 raw files ──►   │ ingest ─► manifest ─► estimate ─► recipe/preflight ─► dataloader    │
                 │                                        │                  │         │
                 │                                 stages/locks        guardrails      │
                 │                                        │                  │         │
                 │                                        └──► gates ◄───────┘         │
                 └──────────┬───────────────────────────────────┬─────────────────────┘
                   extractor adapters                    backend adapters
              (pdf, docx, html, json, tables)      (reference, LLaMA-Factory; others
                                                    behind the same contract later)
```

## One path through every layer

Small enough to run on a CPU, and what `tests/test_pipeline.py` does end to end:

1. `ingest` raw files into shards and a manifest.
2. `estimate` VRAM and GPU-hours for the model on the local machine.
3. `preflight` the recipe against the tokenizer, the checkpoint and the data.
4. Train with a backend, which is handed each step's records by the deterministic loader.
5. Interrupt and resume; the data order is unchanged.
6. Evaluate, and run the promotion gate against the starting checkpoint.

Everything else (more backends, more stage kinds, MoE) plugs into the same seams.

## File layout

```
install.py           installs everything a command needs, then checks it (also builds the container image)
docs/
  SPEC.md            normative spec, with invariant IDs
  WALKTHROUGHS.md    a complete example, commands and recipe, for each way of training
  REVIEW.md          history: what the first draft of the spec left unclear
  ARCHITECTURE.md    this file
src/llmframework/
  cli.py             the command line: convert, recipe, describe, train; chooses a backend per stage
  template.py        build(): the recipe for the data and model at hand; to_yaml()
  errors.py          exception hierarchy with stable problem codes
  manifest.py        Shard, Manifest, build / save / load / verify, licence selection
  ingest.py          Source, convert(): raw files → shards + manifest; the four kinds of record
  corpora.py         converters for collections: a Stack Exchange dump, Project Gutenberg, documentation of repositories
  fetch.py           the fixed folders for raw and converted data, and the download of the most-starred GitHub repositories
  recipe.py          parse_recipe() static validation; preflight() against the world
  estimate.py        Workload, Hardware, estimate(), recommend()
  census.py          TokenCensus: tokens per shard for one tokenizer, kept beside the manifest
  licenses.py        SPDX licence identifiers and their canonical spelling
  calibrate.py       Calibration: a benchmark's measurements and the arithmetic on them (pure)
  benchmark.py       runs the calibration benchmark; the only module that needs PyTorch
  devices.py         whether PyTorch can actually run on a GPU, and what to change if not (pure)
  run.py             run_stage(), run_recipe(): drive a backend; preflight, guardrails, rollback, budget, gate
  record.py          RunRecord: the append-only, hash-chained run record
  dataloader.py      DeterministicLoader: batch(step) is a pure function; resume
  guardrails.py      StabilityMonitor: spike, NaN, router collapse → rollback / abort
  stages.py          stage kinds, locks (constitution, teacher, judge), curriculum ordering
  envs.py            agentic-RL environment contract, reward acceptance
  gates.py           promotion gates
  backends/
    base.py          Backend protocol, capabilities, events (pure)
    reference.py     transformers + PEFT on one device: dense, MoE and MatMul-free models, and the dense-to-MoE conversion
    matmulfree.py    the MatMul-free model in plain PyTorch, and the choice between it and the authors' GPU kernels
    ternary_experts.py  ternary routed experts beside a dense model's MLPs, and the packed form of the result
    llamafactory.py  LLaMA-Factory (a dependency), started as a separate program through its command line
    (axolotl.py, open_instruct.py, olmo_core.py, torchtitan.py: not started)
scripts/
  gpu_check.py       checks the benchmark's extrapolation and the reference backend on a GPU
  llamafactory_check.py  checks the LLaMA-Factory backend against the real engine, on a CPU or a GPU
  matmulfree_check.py    says whose code trains a MatMul-free model here, and compares and times the two
  ternary_experts_check.py  adds ternary experts to a model of its own, trains, packs and measures memory
tests/
  conftest.py                 shared fixtures (documents, fake manifests, a tiny PDF)
  test_manifest.py            M1–M6
  test_init_modes.py          P1–P16
  test_dataloader.py          D1–D6
  test_filtering.py           F1–F4
  test_promotion_gates.py     G1–G6
  test_locks.py               L1–L5
  test_curriculum.py          C1–C6
  test_reward_gates.py        R1–R3, G7–G9
  test_guardrails.py          S1–S4
  test_estimate.py            E1–E9
  test_ingest.py              I1–I8
  test_ingest_formats.py      I9–I12
  test_ingest_layouts.py      I13–I14: preferences, feedback, Alpaca, ShareGPT, OpenAI
  test_calibrate.py           E10–E17 and E20, with synthetic measurements
  test_devices.py             B10, with a stand-in for PyTorch
  test_census.py              T1–T4
  test_licenses.py            M7
  test_benchmark.py           the benchmark itself (skipped without PyTorch)
  test_run.py                 A1–A3, B1–B8, with a scripted backend
  test_stage_data.py          D7, C7: data per stage, and where a stage starts
  test_moe.py                 S4, S6, P19: mixture-of-experts models and the dense-to-MoE conversion, for real
  test_matmulfree.py          Q1–Q5: MatMul-free models, their layers, checkpoints, kernels and recipes, for real
  test_ternary_experts.py     X1–X6: ternary experts on each architecture, trained by the backend, and packed
  test_ingest_split.py        I15–I17: long documents split, PDF text cleaned, badly read files named
  test_corpora.py             I18–I20: a Stack Exchange dump, Project Gutenberg texts, the documentation of repositories
  test_fetch.py               H1–H7: the fixed folders, and fetching repositories from a stand-in for GitHub
  test_template.py            W1–W5: the recipe command, and install.py
  test_archives.py            I21: sources that are archives (.zip, .tar, .7z)
  test_cli.py                 the command line
  test_docs.py                every recipe, command and link in the README and the walkthroughs
  test_reference_backend.py   real training on a CPU (skipped without transformers and PEFT)
  test_llamafactory_backend.py  B12–B17, against a stand-in for the LLaMA-Factory command line
  standin_llamafactory.py     that stand-in: same files in and out, no machine learning
  test_pipeline.py            the slice end to end
```

## Backend adapter contract

```python
class Backend(Protocol):
    name: str
    def capabilities(self) -> frozenset[str]: ...             # {"base", "scratch", "dense", "lora", "sft", ...}
    def versions(self) -> Mapping[str, str]: ...              # for the run record
    def describe_tokenizer(self, recipe) -> TokenizerInfo: ...
    def describe_checkpoint(self, ref, revision) -> CheckpointInfo: ...
    def render(self, recipe, stage, out_dir, *, origin=None) -> list[Path]:   # native config files, for review
    def probe(self, recipe, stage, data, steps, *, origin=None) -> ProbeResult:     # measured peak memory, tokens/s
    def train(self, recipe, stage, data, start, *, out_dir, total_steps, checkpoint_every, origin=None) -> Iterator[Event]: ...
    def evaluate(self, recipe, stage, checkpoint, records, *, origin=None) -> Mapping[str, float]: ...
    def export(self, checkpoint, out_dir) -> CheckpointInfo: ...
```

`origin` is where a stage starts when that is not the recipe's `init`: the checkpoint
exported by an earlier stage.

`run.run_stage` is the only caller. It checks the stage against the backend, verifies the
data, hands the backend the records of each step in the core's order, and reads the events
`train` yields:

```
check_stage ─► verify data ─► render ─► [probe] ─► train ──loss──► guardrail ─► continue
                                                     ▲                 │
                                                     └── rollback ◄────┤ (last good checkpoint, half the learning rate)
                                                                       └─► abort / budget spent
                                         done ─► evaluate start and result ─► exit gate ─► promoted | blocked
                                                                                          │
                                                             export ─► the next stage starts here (run_recipe)
```

Rules for adapters:

- A backend is chosen per stage, so pretraining and post-training can use different engines.
- The stage's needs are checked against `capabilities()`; asking a backend for something
  it does not declare is an error before any work starts.
- `render` writes the engine's own configuration, so a reviewer sees exactly what the
  engine will run. Its hash goes into the run record.
- The backend consumes the core's batches, so determinism is owned by the core, not
  re-implemented per engine.
- `train` is a generator and must be lazy: the core judges each loss before the backend
  does anything else, and stops it by closing the generator. Backends do not decide
  rollbacks, budgets or promotion.
- A backend that trains a mixture-of-experts model reports its expert load with every
  loss; the core stops one that does not.

| Stage need | Backend today | Candidates for real-size runs |
|---|---|---|
| CI, small runs, training from scratch | reference (`transformers` + PEFT) | Olmo-core, TorchTitan |
| `base` SFT with LoRA or QLoRA, preference stages, reward models | LLaMA-Factory | Axolotl, open-instruct |
| MoE: from scratch, adapted, or converted from dense | reference | TorchTitan, Olmo-core |

## What is built, in the order it was built

Done:

1. `errors`, `manifest`, licence selection, and `ingest` for text, Markdown, HTML, XML,
   DOCX, PDF, JSON, JSONL, CSV, TSV, XLSX and XLS.
2. `recipe` validation and preflight.
3. `dataloader`, `guardrails`, `gates`.
4. `estimate`, with placeholder activation constants.
5. `stages` and `envs`.

6. The calibration benchmark (`calibrate` is pure, `benchmark` needs PyTorch).
7. The run loop (`run`), the run record (`record`) and the reference backend, with real
   end-to-end training runs of a tiny model: from scratch, and LoRA on a checkpoint.
8. Chaining stages: each starts from the checkpoint the previous one promoted and exported.
9. The LLaMA-Factory backend: QLoRA, and preference (`dpo`, `kto`) and reward-model stages.
10. Data per stage, and stages that branch off an earlier one.
11. Mixture-of-experts models on the reference backend, and converting a dense checkpoint
    to one (`moe_upcycle`).
12. The command line (`convert`, `describe`, `train`) and a container image for it.
13. MatMul-free models (`backends/matmulfree`) as a third family on the reference backend.
14. Ternary routed experts added to a dense checkpoint (`backends/ternary_experts`), and the
    `pack` command that writes the result for running.

Still to do:

13. A command for estimating.
14. The rest of LLaMA-Factory's methods (freeze-tuning, OFT), training on several GPUs.
15. More backends, one at a time, each behind the same contract tests.
16. The `depth_upscale` transform, and the post-training stage kinds no backend runs yet.
