# llmframework — specification

**Version 0.3.** The core described here is implemented and the contract tests in `tests/`
pass. Not implemented: backend adapters (§12), the probe (§4.3) and the run record (§8).

Words in capitals (MUST, MUST NOT, SHOULD) are requirements. Every requirement that a
machine can check has an ID such as `M3`; the test that enforces it cites the same ID.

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

## 3. Initialization modes

A recipe declares exactly one mode (`P1`).

### 3.1 `base` (default)

Adapt an existing checkpoint. The reference default is the Olmo 3 family: dense,
Apache-2.0, ungated, loads natively in `transformers`, and its training data and code are
public, so provenance can be traced end to end.

- `P2` The checkpoint MUST be pinned by an immutable revision (40-hex commit). Branch and
  tag names (`main`, `v1`) are rejected.
- `P3` The recipe's tokenizer hash MUST equal the checkpoint's. Adding tokens is allowed
  only through an explicit, append-only `tokenizer_extension`.
- `P4` A `base` recipe MUST NOT carry a blueprint: the architecture comes from the
  checkpoint. It MAY pin `architecture_sha256`; a mismatch is an error (`P6`).
- `P5` The pinned revision MUST be the revision actually resolved at preflight.
- `P7` The checkpoint's licence MUST be allowed by the recipe's licence policy.

**Transforms** change a base checkpoint's architecture before training:

| Transform | Effect | Extra requirements |
|---|---|---|
| `moe_upcycle` | dense → mixture-of-experts, experts initialised from the dense MLP | router-collapse guardrail (§9) is mandatory; step-0 outputs MUST match the dense model within tolerance |
| `depth_upscale` | re-stack slices of existing layers | per-layer config (e.g. attention pattern) MUST be re-mapped with the layers |

- `P8` Every transform MUST carry `acknowledge: architecture-change`. Without it the recipe
  is rejected. This is the "gate": nobody upcycles by accident.
- `P9` The tool MUST NOT assume a checkpoint is MoE. The family is read from the
  checkpoint; `moe_upcycle` on an MoE checkpoint is an error.

### 3.2 `scratch`

Initialise a new dense or MoE model.

- `P10` Blueprint, tokenizer hash, seed and schedule are all REQUIRED. A `scratch` recipe
  MUST NOT name a checkpoint.
- `P11` `blueprint.vocab_size` MUST equal the tokenizer's vocabulary size.
- `P12` A blueprint with `family: moe` MUST include the MoE configuration (experts, top-k).
- `P13` `blueprint.max_seq_len` MUST cover the longest context of any stage.

### 3.3 Both modes

- `P14` A budget (`max_gpu_hours` and/or `max_train_tokens`) is REQUIRED.
- `P15` An abort policy (loss-spike factor, NaN behaviour) is REQUIRED.
- `P16` The data manifest MUST be pinned by its id.
- Preflight collects **all** problems and reports them together, each with a stable code.

## 4. Sizing and resource estimation

Before training, the user gets: recommended model size and method, VRAM per device,
GPU-hours, wall-clock time, and the assumptions behind each number.

### 4.1 Inputs

- **Data**: token count `D` from the manifest's token census for the chosen tokenizer,
  times the number of epochs.
- **Resources**: a hardware profile (device name, VRAM, device count, peak FLOP/s at the
  training precision) and a budget in GPU-hours.
- **Intent**: mode, method (`full`, `lora`, `qlora`), context length, batch size.

### 4.2 Compute

```
FLOPs      = c_method × N_active × D_train
GPU-hours  = FLOPs / (peak_flops × MFU) / 3600
wall-hours = GPU-hours / (device_count × scaling_efficiency)
```

`N_active` is the parameters used per token (for MoE: shared weights plus the selected
experts, not all experts). `c_full = 6` (forward 2, backward 4: the standard approximation).
`c_lora = 4` is a **heuristic** pending calibration. MFU (the fraction of peak FLOP/s
actually achieved) defaults to the range 0.20 / 0.35 / 0.50.

- `E1` GPU-hours follow the formula above exactly, given the constants.
- `E2` GPU-hours scale linearly with tokens and do not depend on device count; wall-clock
  time does.
- `E3` Every estimate is a range with `low ≤ expected ≤ high`.

### 4.3 Memory (per device)

```
weights     = N_total     × bytes_per_weight      (fp32 4, bf16 2, 4-bit ≈ 0.5)
gradients   = N_trainable × bytes_per_gradient
optimizer   = N_trainable × optimizer_state_bytes  (AdamW: two states)
activations = batch × seq_len × d_model × layers × k_act × bytes   (÷ layers-ish with checkpointing)
overhead    = runtime context + fragmentation margin
```

- `E4` Full fine-tuning is never estimated below weights + gradients + optimizer state.
- `E5` For the same model: `qlora < lora < full`.
- `E6` VRAM grows with context length and batch size, and shrinks with gradient
  checkpointing.
- `E7` Verdict: `fits` (high bound fits), `marginal` (expected fits, high does not), or
  `exceeds`. `exceeds` MUST come with ordered suggestions: gradient checkpointing, smaller
  micro-batch with accumulation, LoRA, QLoRA, shorter context, smaller model, more devices.
- `E8` Every estimate lists its assumptions. The user is never shown a bare number.

The activation term is the least certain part. Its constants are **placeholders** until
calibrated, so the design is *estimate, then measure*: a `probe` runs a few real steps,
records peak memory and tokens per second, and replaces the analytic figures. Preflight
blocks when a probe peaks above 95% of VRAM. Probe results are stored so the constants
improve over time.

### 4.4 Choosing a size

- `scratch`: from a ladder of blueprints, the largest whose data-to-parameter ratio is at
  least `min_tokens_per_param` (default 20, a configurable heuristic) and whose estimate
  fits both VRAM and the GPU-hour budget. If even the smallest does not qualify, the tool
  recommends `base` mode instead and says why.
- `base`: the largest candidate checkpoint that fits with *some* method, trying `full`,
  then `lora`, then `qlora`.
- `E9` A recommendation always fits VRAM and budget. If nothing fits, the tool raises an
  error naming the shortfall. It never silently picks something that does not fit.

## 5. Data ingestion

Converts raw files into canonical records, grouped into shards and described by a manifest.

**Formats (v1)**: plain text, Markdown, HTML, XML, DOCX, PDF (text layer), JSON, JSONL, CSV,
TSV, XLSX and XLS. Extractors are plug-ins keyed by file suffix, each with a name and
version. PDF, XLSX and XLS need an optional library (`pypdf`, `openpyxl`, `xlrd`); where it
is missing the file is rejected with `extractor_unavailable`. An extractor's version
includes its library's version, because a new release may read the same file differently.
Scanned PDFs need OCR, which is out of scope for v1: they are rejected with `needs_ocr`,
never emitted as empty documents.

**Canonical record**: `{id, text | messages, source: {path, sha256, license, extractor,
extractor_version}}`. `id` is the SHA-256 of the source file's hash, the record's position
in that file and its content. `source.path` is relative to the folder containing all the
inputs, so the result does not depend on where the corpus is mounted. Shards are UTF-8
JSONL with sorted keys and `\n` line endings, so the same input always produces the same
bytes. Text is normalised to NFC with `\n` line endings and no control characters.

- `I1` Every input is accounted for: `discovered = converted + rejected`. Nothing is
  dropped silently; each rejection has a reason code.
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

A file that yields no record gets exactly one whole-file rejection, which is what makes
`I1` checkable.

Planned but not in the first slice: near-duplicate removal, PII and secret scanning,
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

Each run writes an append-only record: recipe hash, manifest id, backend and versions,
hardware, every guardrail event, every rollback, every gate decision with the hashes of
its inputs. This is the audit trail that makes a result reproducible by someone else.

## 9. Stability guardrails

Monitored during training: loss spikes (ratio to a running baseline), NaN/Inf, router
collapse for MoE (expert-load entropy below a threshold), and budget overrun.

- `S1` Stable training continues.
- `S2` A spike or a non-finite loss triggers a rollback to the last good checkpoint.
- `S3` After `max_rollbacks` the run aborts. The count is for the whole run and never
  resets.
- `S4` Router collapse triggers a rollback; balanced load does not.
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
- `C5` Every stage declares a guardrail and an exit gate.
- `C6` Stages cannot be skipped: stage *k* needs the promoted checkpoint of stage *k−1*.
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

The core never imports a training library. A backend adapter declares its capabilities,
describes a checkpoint (tokenizer hash, architecture, family, licence), renders a recipe
stage into the engine's native configuration, runs a probe, trains while emitting events,
and exports a checkpoint.

| Use | Candidate | Licence | Verified 2026-12-20 |
|---|---|---|---|
| scratch, heavy pretraining, MoE | Olmo-core | Apache-2.0 | has an MoE module and HF conversion |
| scratch, heavy pretraining, MoE | TorchTitan | BSD-3-Clause | ships MoE reference models |
| base adaptation, post-training | Axolotl | Apache-2.0 | active, config-driven |
| Olmo post-training | open-instruct | Apache-2.0 | Ai2's post-training codebase |
| CI and small runs | reference adapter (`transformers` + PEFT) | Apache-2.0 | to be written first |

Not yet verified: whether Olmo-core is suitable for adapting a released checkpoint, or
only for pretraining. v0.1 listed it for both; this draft assumes pretraining only.

## 13. Open decisions

1. ~~Name and licence.~~ Settled: `llmframework`, in the `open-model-recipe`
   organisation, under Apache-2.0.
2. **PDF extractor**: implemented with `pypdf` (BSD-3-Clause) as an optional dependency.
   Provisional: extractors are plug-ins, so `pdfminer.six` can replace it. PyMuPDF
   extracts better but is AGPL-3.0, which would constrain the whole project.
3. **Shard format**: uncompressed JSONL (simple, deterministic) now; Parquet or zstd later?
4. **Verification cost**: hashing a multi-terabyte corpus before every run is slow. Allow a
   cached attestation, or hash while streaming?
5. **Unverified rewards**: strictly zero (this draft), or allowed as bounded shaping?
6. **Hardware table**: who maintains peak-FLOP/s figures, and from which source?
7. **What "upscaling" covers**: this draft includes MoE upcycling and depth up-scaling.
8. **Legacy `.doc`**: rejected for now. Reading it needs either a converter such as
   LibreOffice on the machine (which makes the output depend on that installation) or a
   binary-format parser that would have to be proven against real files.
9. **Budget check**: a recommendation must fit the *expected* GPU-hours. Should it have to
   fit the upper bound instead?
