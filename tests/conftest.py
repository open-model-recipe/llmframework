"""Shared fixtures for the contract tests.

Each test cites the invariant it enforces (``M2``, ``P3``, ...) from ``docs/SPEC.md``.
"""

from __future__ import annotations

import copy
import hashlib
import json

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
    "stages": [{"name": "sft", "kind": "sft", "method": "lora", "max_seq_len": 4096}],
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
