# Review of spec v0.1: ambiguities, missing invariants, failure modes

This is a record of how the specification came to be, kept for the reasoning behind its
rules. It describes the first draft, not the tool as it is now: for that, read the README
and `SPEC.md`.

Each item says what was unclear or missing and how v0.2 resolves it. **Open** means it still
needed a decision (now settled: see `SPEC.md` §13). IDs in brackets are the invariants in `SPEC.md`.

## 1. `base` vs `scratch` preflight

### Ambiguities

| # | Issue | Resolution |
|---|---|---|
| A1 | "Checkpoint revision" could be a branch, a tag or a commit. Branches move. | Only 40-hex commits are accepted [P2]. |
| A2 | "Tokenizer compatibility" is undefined: same file, same vocabulary, or same size? Two tokenizers can share a size and map ids differently. | Compatibility means an identical tokenizer hash [P3]. Vocabulary size is a second, weaker check used for `scratch` [P11]. |
| A3 | Adding special tokens to a base model (chat or tool markers) is common but breaks strict hash equality. | An explicit append-only `tokenizer_extension`; how new embeddings are initialised must be stated. |
| A4 | "MoE upcycling" was optional and "gated" without saying what the gate is. | A transform needs a literal acknowledgement, and preserves step-0 outputs [P8]. |
| A5 | Can a `base` recipe also give a blueprint (to assert the architecture)? | No. It may pin `architecture_sha256` instead [P4, P6]. |
| A6 | What the tokenizer hash covers: vocabulary only, or also normaliser, chat template and special-token map? | **Open.** Proposed: all files that affect token ids; chat template hashed separately. |
| A7 | "Budget" has no unit: steps, tokens, GPU-hours or money. | Tokens and GPU-hours [P14]. Money is derived by the user. |
| A8 | "Loss-spike abort" has no definition of a spike or of what happens next. | Ratio to a running baseline; rollback then abort [S2, S3]. |
| A9 | `scratch` "seed": one seed for init, data order and dropout, or separate? | One recipe seed, with derived sub-seeds per purpose, so changing data order does not change initial weights. |

### Missing invariants

- A recipe must have exactly one mode; nothing forbade a mix of both [P1].
- The pinned revision must be the one actually loaded [P5]. Without this a cached or
  mirrored copy passes unnoticed.
- The base checkpoint's own licence was never checked against the data policy [P7].
- `scratch` context length was not tied to the curriculum [P13].
- MoE blueprints had no required fields [P12].
- Preflight should report every problem at once; one-at-a-time failures waste GPU queue
  slots.

### Failure modes

- **Silent embedding misalignment**: the tokenizer changes but the vocabulary size does
  not. Training runs and produces a damaged model. Caught by A2.
- **Upcycling a model that is already MoE**, or assuming MoE weights exist [P9].
- **Depth up-scaling with per-layer configuration**: Olmo 3 alternates sliding-window and
  full attention by layer index. Re-stacking layers without re-mapping that list silently
  changes which layers see full context.
- **Does not fit in memory, discovered after an hour of data loading.** Hence the
  estimator and probe in §4.
- **Budget set but not enforced** when a run is resumed: spend must accumulate across
  resumes in the run record.
- **Gated or deleted upstream checkpoints**: a pinned revision can become unavailable.
  The recipe should be able to name a mirror with the same hash.

## 2. Manifest and provenance

### Ambiguities

| # | Issue | Resolution |
|---|---|---|
| B1 | What is hashed: the file as stored, or its decoded content? Compressed files differ byte-for-byte between library versions. | The stored bytes, and shards are written deterministically (uncompressed JSONL in v1). |
| B2 | "Immutable": the file, or the logical manifest? | Content-addressed: the id is the hash; any edit is a new manifest with a `parent` [M1, M5]. |
| B3 | Where licence tags live: per shard, per source or per record? A shard may mix sources. | Per shard; ingestion never mixes licences within a shard. Sources stay in lineage. |
| B4 | "Quarantine" had no semantics: excluded from training, from evaluation, or both? Who can lift it? | Never loaded for any purpose [F1]. Lifting it is a new manifest with a recorded reason. |
| B5 | "Version lock" for a teacher or judge that is a hosted API: weights can change behind a fixed name. | **Open.** A lock needs a hash; for a hosted model, the lock records the provider's dated snapshot and the run stores a canary transcript to detect drift. |
| B6 | Is the token count part of the manifest? It depends on the tokenizer. | No. It is a sidecar keyed by (manifest id, tokenizer hash). |

### Missing invariants

- Order-independence of the manifest id [M1].
- Missing shards and edited manifest files are tampering too [M3, M4].
- Every shard is accounted for in selection, with a reason when excluded [F3].
- The loader, not just the selection step, must refuse excluded shards [F4].
- Generated data must carry the lock of what generated it [L5].
- Ingestion must account for every input [I1].

### Failure modes

- **Hash checked once, data changed later**: verification at manifest creation only.
  Mitigation: verify before each run, or hash while streaming (decided: both, see §13 no. 4).
- **Unlisted files in a shard directory** picked up by a glob-based loader. The loader
  must read only what the manifest lists.
- **Licence laundering through generation**: a teacher trained on restricted data emits
  "clean" synthetic data. Lineage records the teacher; policy can then exclude by teacher.
- **Quarantine bypass by copy**: the same content re-ingested under a new path. Content
  hashes make this detectable; a deny-list of quarantined hashes makes it enforceable.
- **Scanned PDFs ingested as empty documents**, and HTML boilerplate dominating a corpus.
- **Path-separator and Unicode-normalisation differences** between operating systems
  changing the manifest id. Paths are stored in POSIX form, NFC-normalised.

## 3. Determinism, resume and promotion

### Ambiguities

| # | Issue | Resolution |
|---|---|---|
| C1 | "Deterministic resume": identical data order, or identical weights? | Identical data order always [D2]; identical weights only on the same backend, version and hardware. |
| C2 | Resume by step or by sample count when batch size or device count changes? | Changing either is an error on resume [D4]; a deliberate change is a new, recorded segment. |
| C3 | Promotion "regression" against what: the previous checkpoint, the base model or a fixed reference? | The currently promoted checkpoint of that stage; the base model for the first stage. |
| C4 | Tolerances: absolute or relative, and who accounts for evaluation noise? | Relative per metric. **Open**: require several evaluation seeds and compare with a confidence interval. |
| C5 | "Latency" is hardware-dependent. | Measured on a declared reference profile, otherwise not comparable. |
| C6 | "Schema/tool accuracy" and "grounding" had no definitions. | Named metric families in §11; exact suites are per recipe. |

### Missing invariants

- Each record exactly once per epoch [D3]; disjoint batches across ranks [D6].
- Fail-closed behaviour for missing or non-finite metrics [G3].
- No averaging: a regression cannot be bought with a gain elsewhere [G2].
- Candidate and baseline must be evaluated identically [G7].
- A first promotion needs an explicit bootstrap flag [G6].

### Failure modes

- **Rollback loops**: a deterministic replay hits the same spike. A rollback must change
  something and is capped [S3].
- **Judge drift mistaken for model improvement**: the judge is updated between two
  evaluations. Blocked as `incomparable` [G7].
- **Reward hacking**: the model edits tests, skips them, or games the judge. Protected-path
  hashing [R2], verification-required rewards [R1] and the divergence gate [G9].
- **Evaluation-set contamination**: evaluation items leak into training shards. Mitigation:
  hash evaluation items and reject shards containing them (planned).
- **Stage skipping**: a later curriculum stage starts from an unpromoted checkpoint [C6].
- **Context extension that degrades short-context quality**, unnoticed because only long
  contexts are evaluated.
- **Router collapse after upcycling**: all tokens routed to one expert; loss looks fine for
  a while [S4].

## 4. Things v0.1 did not cover at all

- Telling the user what a run will cost before it starts (§4).
- Getting from raw documents to shards (§5).
- A run record, without which gates and rollbacks cannot be audited (§8).
- Evaluation noise, multi-seed runs and statistical tests for gates (**open**).
- Privacy: PII and secret scanning during ingestion (planned).
- Security of the agentic sandbox: this spec defines the contract, not the isolation
  technology, which needs its own review before any untrusted code runs.
