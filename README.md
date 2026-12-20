<p align="center">
  <img src="assets/logo.svg" width="128" height="128" alt="llmframework logo: a graphics card with two fans">
</p>

# llmframework

A model-agnostic, provenance-first tool for producing language models: adapt an existing
checkpoint (`base`, the default, e.g. Olmo 3) or initialise a new one (`scratch`), with
pinned data, cost estimates up front, deterministic training order and promotion gates.

**Status: the pipeline runs end to end with a reference backend; production backends do
not exist yet.** Tested on a CPU: converting raw files into pinned shards, validating a
recipe, estimating VRAM and GPU-hours, deterministic data order with exact resume,
stability guardrails with rollback, a tamper-evident run record, and promotion gates. The
reference backend (`transformers` + PEFT) trains a model from scratch or with LoRA on a
checkpoint. It is built for small runs on one device, not for speed, and has only been run
on a CPU with tiny models. QLoRA, MoE, data per stage and a command line are still to do.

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
| JSON, JSON Lines | `.json` `.jsonl` `.ndjson` | one record per object | a `text` field or a mapping |
| CSV, TSV | `.csv` `.tsv` | one record per row | a `text` column or a mapping |
| Excel | `.xlsx` `.xlsm` `.xls` | one record per row, sheet by sheet | `openpyxl` / `xlrd`, and a `text` column or a mapping |

Licences are SPDX identifiers (`Apache-2.0`, `CC-BY-4.0`, ...) or `LicenseRef-<name>`; a
source with no licence is kept but quarantined, and a misspelt one is an error.

Legacy binary Word files (`.doc`) are not read: they are rejected as `needs_conversion`, so
save them as `.docx` first. Anything a file cannot give is reported with a reason; nothing
is dropped silently.

```python
from pathlib import Path
from llmframework.ingest import Source, convert

report = convert(
    [
        Source(Path("raw/handbook.pdf"), license="CC-BY-4.0"),
        Source(Path("raw/tickets.csv"), license="Apache-2.0", mapping={"text": "description"}),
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
range and lists what it assumed. `pip install "llmframework[bench]"` adds PyTorch.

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
interrupted. `pip install "llmframework[reference]"` adds the libraries the reference
backend needs.

### Checking a GPU

The benchmark's memory measurement and the reference backend's GPU path can be checked on
any machine with a CUDA GPU:

```
python -m pip install -e ".[dev,reference]"
python scripts/gpu_check.py
```

It measures shallow copies of a model, extrapolates to the full depth, then measures the
full depth to see how close the extrapolation was; and it trains, repeats and resumes a
small model on the GPU. It downloads nothing and prints a JSON report.

## Install and run the tests

```
python -m pip install -e ".[dev]"
python -m pytest
```

The core has no required dependencies. `pip install "llmframework[formats]"` adds the
readers for PDF and Excel files.

## Licence

[Apache-2.0](LICENSE).
