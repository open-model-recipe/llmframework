<p align="center">
  <img src="assets/logo.svg" width="128" height="128" alt="llmframework logo: a graphics card with two fans">
</p>

# llmframework

A model-agnostic, provenance-first tool for producing language models: adapt an existing
checkpoint (`base`, the default, e.g. Olmo 3) or initialise a new one (`scratch`), with
pinned data, cost estimates up front, deterministic training order and promotion gates.

**Status: the core is implemented; no training backend exists yet.** Everything up to and
around training works and is tested on a CPU: converting raw files into pinned shards,
validating a recipe, estimating VRAM and GPU-hours, deterministic data order with exact
resume, stability guardrails, post-training locks and promotion gates. What is missing is
the adapter that hands a recipe to a training engine, so the tool cannot train a model yet.
The estimator's own constants are uncalibrated placeholders; a short benchmark on your
device replaces them with measurements (see below).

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

## Install and run the tests

```
python -m pip install -e ".[dev]"
python -m pytest
```

The core has no required dependencies. `pip install "llmframework[formats]"` adds the
readers for PDF and Excel files.

## Licence

[Apache-2.0](LICENSE).
