"""Shared fixtures for the contract tests.

Each test cites the invariant it enforces (``M2``, ``P3``, ...) from ``docs/SPEC.md``.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import zipfile
import zlib
from xml.sax.saxutils import escape

import pytest

from llmframework.manifest import Manifest, Shard

REVISION = "a81bae42db3975be1671e27b9c9a56da1a9f980f"  # allenai/Olmo-3-1025-7B, 2026-12-20
TOKENIZER = "1" * 64
OTHER_TOKENIZER = "2" * 64
ARCHITECTURE = "3" * 64
MANIFEST_ID = "4" * 64


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_jsonl(path, texts) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"id": sha(t), "text": t}, sort_keys=True) for t in texts]
    path.write_bytes(("\n".join(lines) + "\n").encode())


@pytest.fixture
def corpus(tmp_path):
    """Three real shards on disk with three different licences: (root, entries)."""
    root = tmp_path / "data"
    write_jsonl(root / "shards/a.jsonl", ["alpha one", "alpha two", "alpha three"])
    write_jsonl(root / "shards/b.jsonl", ["beta one", "beta two"])
    write_jsonl(root / "shards/c.jsonl", ["gamma one", "gamma two", "gamma three", "gamma four"])
    entries = [
        {"path": "shards/a.jsonl", "license": "Apache-2.0"},
        {"path": "shards/b.jsonl", "license": "CC-BY-4.0"},
        {"path": "shards/c.jsonl", "license": "CC-BY-NC-4.0"},
    ]
    return root, entries


@pytest.fixture
def fake_manifest():
    """Factory for a manifest that needs no files: only shard sizes matter."""

    def make(records=(5, 7, 4), licenses=None, quarantine=None, salt="") -> Manifest:
        licenses = licenses or ["Apache-2.0"] * len(records)
        quarantine = quarantine or [None] * len(records)
        return Manifest(
            shards=tuple(
                Shard(f"shards/{i}.jsonl", sha(f"{salt}shard-{i}"), 100 * n, n, licenses[i], quarantine[i])
                for i, n in enumerate(records)
            )
        )

    return make


_BASE = {
    "spec": 1,
    "name": "olmo3-7b-specialist",
    "init": {
        "mode": "base",
        "checkpoint": "allenai/Olmo-3-1025-7B",
        "revision": REVISION,
        "tokenizer_sha256": TOKENIZER,
    },
    "data": {"manifest": MANIFEST_ID, "licenses": ["Apache-2.0", "CC-BY-4.0"]},
    "budget": {"max_gpu_hours": 40, "max_train_tokens": 5.0e7},
    "abort": {"loss_spike_factor": 3.0, "on_nan": "rollback"},
    "stages": [
        {
            "name": "sft",
            "kind": "sft",
            "method": "lora",
            "max_seq_len": 4096,
            "exit_gate": [{"metric": "eval_loss", "higher_is_better": False, "max_regression": 0.02}],
        }
    ],
}

_SCRATCH = {
    **_BASE,
    "name": "tiny-dense-from-scratch",
    "init": {
        "mode": "scratch",
        "blueprint": {
            "family": "dense",
            "vocab_size": 32000,
            "d_model": 512,
            "n_layers": 8,
            "n_heads": 8,
            "max_seq_len": 4096,
        },
        "tokenizer_sha256": TOKENIZER,
        "seed": 1234,
        "schedule": {"warmup_steps": 1000, "peak_lr": 3.0e-4, "decay": "cosine"},
    },
}


@pytest.fixture
def base_doc():
    """A valid ``base`` recipe document; tests mutate their own copy."""
    return copy.deepcopy(_BASE)


@pytest.fixture
def scratch_doc():
    """A valid ``scratch`` recipe document; tests mutate their own copy."""
    return copy.deepcopy(_SCRATCH)


def make_pdf(text: str | None) -> bytes:
    """A minimal one-page PDF. ``text=None`` gives a page with no text layer (a "scan")."""
    content = b"BT /F1 12 Tf 72 720 Td (" + text.encode("latin-1") + b") Tj ET" if text else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += str(number).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root 1 0 R >>\n"
    out += b"startxref\n" + str(xref).encode() + b"\n%%EOF\n"
    return bytes(out)


def make_pdf_pages(pages: list[list[str]]) -> bytes:
    """A PDF with one page for each list of lines. A page with no lines has no text layer."""
    count = len(pages)
    kids = " ".join(f"{4 + 2 * index} 0 R" for index in range(count))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for index, lines in enumerate(pages):
        content = b"\n".join(
            b"BT /F1 10 Tf 72 " + str(740 - 14 * row).encode() + b" Td (" + line.encode("latin-1") + b") Tj ET"
            for row, line in enumerate(lines)
        )
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * index} 0 R "
                       f"/Resources << /Font << /F1 3 0 R >> >> >>".encode())  # fmt: skip
        objects.append(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += str(number).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root 1 0 R >>\n"
    out += b"startxref\n" + str(xref).encode() + b"\n%%EOF\n"
    return bytes(out)


_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def make_docx(body_xml: str) -> bytes:
    """A minimal Word document whose body is ``body_xml`` (WordprocessingML, prefix ``w``)."""
    document = f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{_W}"><w:body>{body_xml}</w:body></w:document>'
    parts = {
        "[Content_Types].xml": '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/'
        'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
        'relationships+xml"/><Default Extension="xml" ContentType="application/vnd.openxmlformats-officedocument.'
        'wordprocessingml.document.main+xml"/></Types>',
        "_rels/.rels": '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/document.xml": document,
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    return out.getvalue()


def paragraph(text: str) -> str:
    return f"<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>"


# A legacy Excel 97-2003 workbook, written once with xlwt and stored compressed. Sheet
# "Notes": header (body, lang); "first xls row"; "second xls row"; an empty row; a row whose
# body is the number 42. Sheet "Other": header (title) and one row: no content column.
_XLS = (
    "eNrtWE1o1EAU/iabbH/obnfrttAKJRSsWnsRL17aVUF7slYviii67UZduiaSjWg9aLX2KAieFC+FXvRQ9eIPiujNg1DRgyAIrR57"
    "EhQ8tI1v3iZ1d82hC3Wxki/Mm5c33/xk5s2bJO9mk3NTjzrmUYF+RLDsNiBaYhOUGvybBKjcdaXq5/WU3BDrCg31tJBRDc9jb+vk"
    "Gsr1noeCh+prksAXSsdwDoOWaeg1xB4eQ0bIMfQJlXxPwV1KcbTzuFpYjrDcwPIBc1+w3MWWGyz7iDsnjmI2Pdiz0/PjI0oXl8VJ"
    "CjzhOp/Ysh2teCP9+MpNUeRq2G3nMvl/s6BTbcI0aOUGDNOwM/k5pGgJp/HD1YHv/l59pYf22toFyP6z3F4XYL+lqMA43JNCOuIk"
    "YkipskSjDecYBWnoiRYNB5wzhr2I4xyC5V4l4rCVHaMsnzFPx4BTObvg6BfzBd22LpAzG2YcKBgjlpn1rRrg5Jy80QaYlk4ljmE6"
    "lOfPnzV1at9olDGeY0KiLCbEeKc0kcyimfUk75cERf3Fe9/e7x8eSp9gyzifA8XTYpN8PLi4KmtQ5TiKzyIhuT0st7G8xq1uZL2D"
    "ZYqYlHcPtXrKvgnmXOfSbupnB+NDenOJvoX0yYWDTzsnv6a3kj4zMH8pNfMxPYUumros1ZfXBHpFr7hzW+JZ2s+FF1c+s2z/I8bU"
    "Kwlv7K53JDZjCY2sJlkW7+TsCI8vAviC+YrHF8yPeHwlgK8wX/X4Shk/UsF/SYwI8+UYJEOtYFxWGtmWxH2vRXWlxX6lBY9ldxRD"
    "f6MWXqGslK9XrxCBXqGV+IEI9IOoP+8ImvcQIUKECBEiRIi1hfDevCLFDwp+W4l6Hxjyv84SpeXwN8l/i0Ow6HLos3QvTMptjFXl"
    "P23QhN+WWGUd/3+hxGHq3cYohnkco1X7L72Zi9LnWXXFxNptoWr7X65mnH+5/199Vw5k"
)


def make_xls() -> bytes:
    return zlib.decompress(base64.b64decode(_XLS))
