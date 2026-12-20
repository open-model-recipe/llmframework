# Architecture: minimal vertical slice

## Principle

A dependency-free **core** owns every rule in the spec (hashing, validation, estimation,
data order, gates). **Adapters** at the edges do the heavy work (extract a PDF, train a
model) and can be swapped without touching the rules. The core never imports a training
library, so every contract test runs in seconds on a laptop.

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
  ingest.py          Source, convert(): raw files → shards + manifest
  recipe.py          parse_recipe() static validation; preflight() against the world
  estimate.py        Workload, Hardware, estimate(), recommend()
  census.py          TokenCensus: tokens per shard for one tokenizer, kept beside the manifest
  licenses.py        SPDX licence identifiers and their canonical spelling
  calibrate.py       Calibration: a benchmark's measurements and the arithmetic on them (pure)
  benchmark.py       runs the calibration benchmark; the only module that needs PyTorch
  dataloader.py      DeterministicLoader: batch(step) is a pure function; resume
  guardrails.py      StabilityMonitor: spike, NaN, router collapse → rollback / abort
  stages.py          locks (constitution, teacher, judge), curriculum ordering
  envs.py            agentic-RL environment contract, reward acceptance
  gates.py           promotion gates
  backends/
    base.py          Backend protocol and capability flags
    (reference.py, axolotl.py, open_instruct.py, olmo_core.py, torchtitan.py: after review)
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
  test_calibrate.py           E10–E17, with synthetic measurements
  test_census.py              T1–T4
  test_licenses.py            M7
  test_benchmark.py           the benchmark itself (skipped without PyTorch)
  test_pipeline.py            the slice end to end
```

## Backend adapter contract

```python
class Backend(Protocol):
    name: str
    def capabilities(self) -> frozenset[str]: ...            # {"base", "scratch", "moe", "lora", ...}
    def describe_checkpoint(self, ref, revision) -> CheckpointInfo: ...
    def render(self, recipe, stage, out_dir) -> list[Path]:  # native config files, for review
    def probe(self, recipe, stage, steps) -> ProbeResult:    # measured peak memory, tokens/s
    def train(self, recipe, stage, loader, state) -> Iterator[Event]: ...
    def export(self, checkpoint, out_dir) -> CheckpointInfo: ...
```

Rules for adapters:

- A backend is chosen per stage, so pretraining and post-training can use different engines.
- Preflight checks the stage's needs against `capabilities()`; asking a backend for
  something it does not declare is an error before any work starts.
- `render` writes the engine's own configuration untouched, so a reviewer sees exactly what
  the engine will run and nothing is lost in translation.
- The backend consumes batches from the core's loader (or proves it reproduces the same
  order), so determinism is owned by the core, not re-implemented per engine.
- `train` reports losses and expert load as events; the core's guardrails decide on
  rollback. Backends do not decide promotion.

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

Still to do:

6. Reference backend (`transformers` + PEFT) and a real end-to-end training run.
7. The real-model probe before training. (The calibration benchmark, which measures a
   shallow copy of the model, is done: `calibrate` is pure, `benchmark` needs PyTorch.)
8. The run record (§8 of the spec) and a command-line entry point.
9. Real backends, one at a time, each behind the same contract tests.
