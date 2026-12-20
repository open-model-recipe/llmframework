# Architecture: minimal vertical slice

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
                 (pdf, html, json, text)        (reference, Axolotl, open-instruct,
                                                        Olmo-core, TorchTitan)
```

## The first slice

One thin path through every layer, small enough to run on a CPU:

1. `ingest` three files (HTML, JSONL, PDF) into shards and a manifest.
2. `estimate` VRAM and GPU-hours for a tiny model on the local machine.
3. `preflight` a `base` recipe and a `scratch` recipe.
4. Train a few hundred steps with the **reference backend** using the deterministic loader.
5. Interrupt and resume; confirm the data order is unchanged.
6. Evaluate, and run the promotion gate against the starting checkpoint.

Everything after that (real backends, RL environments, MoE) plugs into the same seams.

## File layout

```
docs/
  SPEC.md            normative spec, with invariant IDs
  REVIEW.md          ambiguities, missing invariants, failure modes
  ARCHITECTURE.md    this file
src/llmframework/
  errors.py          exception hierarchy with stable problem codes
  manifest.py        Shard, Manifest, build / save / load / verify, licence selection
  ingest.py          Source, convert(): raw files → shards + manifest; the four kinds of record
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
    reference.py     transformers + PEFT on one device; the only module that needs them
    llamafactory.py  LLaMA-Factory (a dependency), started as a separate program through its command line
    (axolotl.py, open_instruct.py, olmo_core.py, torchtitan.py: not started)
scripts/
  gpu_check.py       checks the benchmark's extrapolation and the reference backend on a GPU
  llamafactory_check.py  checks the LLaMA-Factory backend against the real engine, on a CPU or a GPU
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
    def render(self, recipe, stage, out_dir) -> list[Path]:   # native config files, for review
    def probe(self, recipe, stage, data, steps) -> ProbeResult:     # measured peak memory, tokens/s
    def train(self, recipe, stage, data, start, *, out_dir, total_steps, checkpoint_every) -> Iterator[Event]: ...
    def evaluate(self, recipe, stage, checkpoint, records) -> Mapping[str, float]: ...
    def export(self, checkpoint, out_dir) -> CheckpointInfo: ...
```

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

| Stage need | First choice | Alternative |
|---|---|---|
| CI, tiny runs, first slice | reference (`transformers` + PEFT) | |
| `base` SFT / LoRA / QLoRA | Axolotl | reference |
| Olmo-family post-training (SFT, preference, RL) | open-instruct | Axolotl |
| `scratch` dense pretraining | Olmo-core | TorchTitan |
| `scratch` or upcycled MoE | TorchTitan | Olmo-core |

## Order of implementation

Done (the core, all of it tested on a CPU):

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

Still to do:

9. A command-line entry point.
10. Data per stage, for stages that train on generated data.
11. Real backends, one at a time, each behind the same contract tests.
12. Transforms (MoE upcycling, depth up-scaling), which need a backend that supports them.
