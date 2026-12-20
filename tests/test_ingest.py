"""Raw-data conversion: PDF, HTML, JSON, text → shards + manifest (SPEC §5, I1–I8)."""

import hashlib
import json

import pytest
from conftest import make_pdf

from llmframework.ingest import Source, convert, read_records
from llmframework.manifest import QUARANTINE_UNKNOWN_LICENSE, LicensePolicy, select_shards, verify_manifest

HTML = """<!doctype html>
<html><head><title>Field guide</title>
<style>body { color: red; }</style>
<script>trackVisitor("secret-id");</script></head>
<body><nav><a href="/">Home</a> <a href="/about">About</a></nav>
<article><h1>Provenance</h1><p>Every shard has a <b>hash</b> &amp; a licence.</p></article>
<footer>Cookie settings</footer></body></html>"""


@pytest.fixture
def raw(tmp_path):
    """One of each supported kind, plus the awkward cases."""
    root = tmp_path / "raw"
    root.mkdir()
    (root / "page.html").write_text(HTML, encoding="utf-8")
    (root / "notes.txt").write_text("Plain text with an accent: café.\n", encoding="utf-8")
    (root / "data.jsonl").write_text(
        '{"body": "first row", "lang": "en"}\n{"body": "second row", \n{"body": "third row", "lang": "en"}\n',
        encoding="utf-8",
    )
    (root / "list.json").write_text(json.dumps([{"body": "from an array"}, {"body": "also from an array"}]))
    (root / "nomap.json").write_text(json.dumps([{"title": "no text field and no mapping"}]))
    (root / "doc.pdf").write_bytes(make_pdf("Provenance matters"))
    (root / "scan.pdf").write_bytes(make_pdf(None))
    (root / "blob.xyz").write_bytes(b"\x00\x01\x02")
    body = {"text": "body"}
    return [
        Source(root / "page.html", license="CC-BY-4.0"),
        Source(root / "notes.txt", license="CC-BY-4.0"),
        Source(root / "data.jsonl", license="Apache-2.0", mapping=body),
        Source(root / "list.json", license="Apache-2.0", mapping=body),
        Source(root / "nomap.json", license="Apache-2.0"),
        Source(root / "doc.pdf", license="CC-BY-4.0"),
        Source(root / "scan.pdf", license="CC-BY-4.0"),
        Source(root / "blob.xyz", license="CC-BY-4.0"),
    ]


def texts_from(report, out, filename) -> list[str]:
    return [r["text"] for r in read_records(report.manifest, out) if r["source"]["path"].endswith(filename)]


def rejected(report) -> dict[tuple[str, str | None], str]:
    return {(r.source.replace("\\", "/").rsplit("/", 1)[-1], r.locator): r.reason for r in report.rejections}


def test_every_input_is_accounted_for(raw, tmp_path):
    """I1: five files convert, three are rejected whole, nothing vanishes."""
    report = convert(raw, tmp_path / "out")
    whole_file = [r for r in report.rejections if r.locator is None]
    assert report.discovered == 8
    assert report.converted == 5
    assert report.converted + len(whole_file) == report.discovered
    assert report.records == len(list(read_records(report.manifest, tmp_path / "out"))) == 7


def test_conversion_is_deterministic(raw, tmp_path):
    """I2"""
    first = convert(raw, tmp_path / "out1")
    second = convert(list(reversed(raw)), tmp_path / "out2")
    assert first.manifest.id == second.manifest.id


def test_records_carry_the_hash_of_their_source_file(raw, tmp_path):
    """I3"""
    report = convert(raw, tmp_path / "out")
    by_name = {source.path.name: hashlib.sha256(source.path.read_bytes()).hexdigest() for source in raw}
    records = list(read_records(report.manifest, tmp_path / "out"))
    assert records
    for record in records:
        name = record["source"]["path"].replace("\\", "/").rsplit("/", 1)[-1]
        assert record["source"]["sha256"] == by_name[name]
        assert record["source"]["extractor"] and record["source"]["extractor_version"]


def test_html_keeps_visible_text_and_drops_boilerplate(raw, tmp_path):
    """I4"""
    report = convert(raw, tmp_path / "out")
    (text,) = texts_from(report, tmp_path / "out", "page.html")
    assert "Provenance" in text
    assert "Every shard has a hash & a licence." in text
    for unwanted in ("trackVisitor", "secret-id", "color: red", "Cookie settings", "About", "<b>"):
        assert unwanted not in text


def test_plain_text_keeps_its_unicode(raw, tmp_path):
    report = convert(raw, tmp_path / "out")
    assert texts_from(report, tmp_path / "out", "notes.txt") == ["Plain text with an accent: café."]


def test_json_uses_the_field_mapping(raw, tmp_path):
    """I5"""
    report = convert(raw, tmp_path / "out")
    assert texts_from(report, tmp_path / "out", "list.json") == ["from an array", "also from an array"]


def test_malformed_json_line_is_rejected_alone(raw, tmp_path):
    """I5: one bad line does not cost the file, and is not skipped silently."""
    report = convert(raw, tmp_path / "out")
    assert texts_from(report, tmp_path / "out", "data.jsonl") == ["first row", "third row"]
    assert rejected(report)[("data.jsonl", "line 2")] == "malformed_json"


def test_json_without_a_text_field_needs_a_mapping(raw, tmp_path):
    """I5: the tool does not guess which field is the content."""
    report = convert(raw, tmp_path / "out")
    assert rejected(report)[("nomap.json", None)] == "missing_mapping"


def test_pdf_text_is_extracted(raw, tmp_path):
    report = convert(raw, tmp_path / "out")
    (text,) = texts_from(report, tmp_path / "out", "doc.pdf")
    assert "Provenance matters" in text


def test_scanned_pdf_is_rejected_not_emitted_empty(raw, tmp_path):
    """§5: no text layer means OCR is needed; an empty document is worse than none."""
    report = convert(raw, tmp_path / "out")
    assert rejected(report)[("scan.pdf", None)] == "needs_ocr"
    assert texts_from(report, tmp_path / "out", "scan.pdf") == []


def test_unsupported_format_is_rejected(raw, tmp_path):
    """I7"""
    report = convert(raw, tmp_path / "out")
    assert rejected(report)[("blob.xyz", None)] == "unsupported_format"


def test_source_without_a_license_is_quarantined(raw, tmp_path):
    """I6: the data is kept for review, and cannot be trained on."""
    unlicensed = [Source(raw[1].path, license=None), raw[0]]
    report = convert(unlicensed, tmp_path / "out")
    quarantined = [s for s in report.manifest.shards if s.quarantine == QUARANTINE_UNKNOWN_LICENSE]
    assert len(quarantined) == 1
    selection = select_shards(report.manifest, LicensePolicy(allowed=frozenset({"CC-BY-4.0", "UNKNOWN"})))
    assert quarantined[0] not in selection.included
    assert len(selection.included) == 1


def test_licenses_are_never_mixed_within_a_shard(raw, tmp_path):
    """§5, §6: the licence is recorded per shard, so a shard has exactly one."""
    report = convert(raw, tmp_path / "out")
    assert {s.license for s in report.manifest.shards} == {"CC-BY-4.0", "Apache-2.0"}
    licenses_by_shard = {}
    for shard in report.manifest.shards:
        lines = (tmp_path / "out" / shard.path).read_text(encoding="utf-8").splitlines()
        assert len(lines) == shard.records
        licenses_by_shard[shard.path] = {json.loads(line)["source"]["license"] for line in lines}
    assert all(found == {s.license} for s in report.manifest.shards for found in [licenses_by_shard[s.path]])


def test_manifest_from_ingestion_verifies(raw, tmp_path):
    """I8"""
    report = convert(raw, tmp_path / "out")
    verify_manifest(report.manifest, tmp_path / "out")
