"""Further raw formats: DOCX, XML, CSV/TSV, XLSX, XLS, and the .doc rejection (SPEC §5, I9–I12)."""

import sys

import openpyxl
import pytest
from conftest import make_docx, make_xls, paragraph

from llmframework.ingest import Source, convert, read_records
from llmframework.manifest import verify_manifest

BODY = {"text": "body"}


def ingest(tmp_path, name, content, **source):
    """Convert one file; returns (texts, {locator: reason})."""
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    path = raw / name
    path.write_bytes(content) if isinstance(content, bytes) else path.write_text(content, encoding="utf-8")
    out = tmp_path / f"out-{name}"
    report = convert([Source(path, license="CC-BY-4.0", **source)], out)
    verify_manifest(report.manifest, out)
    records = list(read_records(report.manifest, out))
    assert all(r["source"]["extractor"] and r["source"]["extractor_version"] for r in records)
    return [r["text"] for r in records], {r.locator: r.reason for r in report.rejections}


# -------------------------------------------------------------------------------- Word


def test_docx_body_text_is_extracted_one_paragraph_per_line(tmp_path):
    body = (
        paragraph("Provenance first")
        + "<w:p><w:r><w:t>Split </w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>across</w:t></w:r>"
        "<w:r><w:t xml:space='preserve'> runs</w:t></w:r></w:p>"
        + "<w:tbl><w:tr><w:tc>" + paragraph("cell one") + "</w:tc><w:tc>" + paragraph("cell two")
        + "</w:tc></w:tr></w:tbl>"
        + "<w:p><w:r><w:t>before</w:t><w:tab/><w:t>after</w:t><w:br/><w:t>next line</w:t></w:r></w:p>"
    )
    texts, rejections = ingest(tmp_path, "report.docx", make_docx(body))
    assert texts == ["Provenance first\nSplit across runs\ncell one\ncell two\nbefore\tafter\nnext line"]
    assert rejections == {}


def test_docx_text_deleted_under_tracked_changes_is_not_training_data(tmp_path):
    body = "<w:p><w:r><w:t>kept</w:t></w:r><w:del><w:r><w:delText> removed</w:delText></w:r></w:del></w:p>"
    texts, _ = ingest(tmp_path, "tracked.docx", make_docx(body))
    assert texts == ["kept"]


@pytest.mark.parametrize(
    "content, reason",
    [
        (b"not a zip archive", "malformed_docx"),
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64, "encrypted"),
        (make_docx(""), "empty"),
    ],
)
def test_unreadable_docx_is_rejected_with_a_reason(tmp_path, content, reason):
    texts, rejections = ingest(tmp_path, "bad.docx", content)
    assert texts == [] and rejections == {None: reason}


def test_legacy_doc_is_rejected_not_guessed_at(tmp_path):
    """I10: the binary .doc format is not read; the user is told to convert it."""
    texts, rejections = ingest(tmp_path, "old.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    assert texts == [] and rejections == {None: "needs_conversion"}


# --------------------------------------------------------------------------------- XML

ARTICLE = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns="http://example.org/ns">
  <title>Field guide</title>
  <!-- a comment is not content -->
  <section>
    <p>Every shard has a <b>hash</b> &amp; a licence.</p>
    <p>Second paragraph.</p>
  </section>
</article>"""

FEED = """<feed>
  <entry><id>1</id><body>first entry</body></entry>
  <entry><id>2</id><body>second <i>entry</i></body></entry>
  <entry><id>3</id></entry>
</feed>"""


def test_xml_document_becomes_one_record_of_its_text(tmp_path):
    """I11: inline markup stays in its sentence; block elements get their own line."""
    texts, _ = ingest(tmp_path, "article.xml", ARTICLE)
    assert texts == ["Field guide\nEvery shard has a hash & a licence.\nSecond paragraph."]


def test_xml_mapping_splits_records_and_names_the_content_element(tmp_path):
    """I11"""
    texts, rejections = ingest(tmp_path, "feed.xml", FEED, mapping={"record": "entry", "text": "body"})
    assert texts == ["first entry", "second entry"]
    assert rejections == {"entry 3": "missing_field"}


def test_xml_record_element_that_does_not_exist_rejects_the_file(tmp_path):
    texts, rejections = ingest(tmp_path, "feed.xml", FEED, mapping={"record": "item"})
    assert texts == [] and rejections == {None: "missing_field"}


def test_xml_that_declares_entities_is_refused(tmp_path):
    """I12: entity declarations are how XML bombs and local-file reads are built."""
    bomb = '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><d>&b;</d>'
    external = '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]><d>&x;</d>'
    for name, content in (("bomb.xml", bomb), ("external.xml", external)):
        texts, rejections = ingest(tmp_path, name, content)
        assert texts == [] and rejections == {None: "unsafe_xml"}


def test_malformed_xml_is_rejected(tmp_path):
    texts, rejections = ingest(tmp_path, "broken.xml", "<a><b>unclosed</a>")
    assert texts == [] and rejections == {None: "malformed_xml"}


# ---------------------------------------------------------------------- delimited text

CSV = 'body,lang\nfirst row,en\n"second row, with a comma\nand a line break",en\n,en\n\nlast row,en\n'


def test_csv_uses_the_column_mapping(tmp_path):
    """I9: one record per row; a row with no content is rejected alone, not dropped."""
    texts, rejections = ingest(tmp_path, "table.csv", CSV, mapping=BODY)
    assert texts == ["first row", "second row, with a comma\nand a line break", "last row"]
    assert rejections == {"row 4": "empty"}


def test_csv_with_a_text_column_needs_no_mapping(tmp_path):
    """I9"""
    texts, _ = ingest(tmp_path, "plain.csv", "id,text\n1,alpha\n2,beta\n")
    assert texts == ["alpha", "beta"]


def test_csv_without_a_text_column_or_mapping_is_rejected(tmp_path):
    """I9: the tool does not guess which column is the content."""
    texts, rejections = ingest(tmp_path, "table.csv", CSV)
    assert texts == [] and rejections == {None: "missing_mapping"}


def test_csv_mapping_to_a_column_that_does_not_exist_is_rejected(tmp_path):
    texts, rejections = ingest(tmp_path, "table.csv", CSV, mapping={"text": "content"})
    assert texts == [] and rejections == {None: "missing_field"}


def test_tsv_is_tab_separated(tmp_path):
    texts, _ = ingest(tmp_path, "table.tsv", "body\tlang\nwith, a comma\ten\n", mapping=BODY)
    assert texts == ["with, a comma"]


# ------------------------------------------------------------------------ spreadsheets

SHEET_REJECTIONS = {"sheet Notes row 5": "missing_field", "sheet Other": "missing_field"}


def make_xlsx(path) -> None:
    workbook = openpyxl.Workbook()
    notes = workbook.active
    notes.title = "Notes"
    for row in (["body", "lang"], ["first xlsx row", "en"], ["second xlsx row", "en"], [None, None], [42, "en"]):
        notes.append(row)
    other = workbook.create_sheet("Other")
    other.append(["title"])
    other.append(["no content column here"])
    workbook.save(path)


def test_xlsx_rows_become_records_sheet_by_sheet(tmp_path):
    """I9: empty rows are not data; a number is not text; a sheet without the column is reported."""
    make_xlsx(tmp_path / "book.xlsx")
    texts, rejections = ingest(tmp_path, "book.xlsx", (tmp_path / "book.xlsx").read_bytes(), mapping=BODY)
    assert texts == ["first xlsx row", "second xlsx row"]
    assert rejections == SHEET_REJECTIONS


def test_legacy_xls_rows_become_records(tmp_path):
    """I9"""
    texts, rejections = ingest(tmp_path, "book.xls", make_xls(), mapping=BODY)
    assert texts == ["first xls row", "second xls row"]
    assert rejections == SHEET_REJECTIONS


def test_damaged_spreadsheet_is_rejected(tmp_path):
    for name in ("bad.xlsx", "bad.xls"):
        texts, rejections = ingest(tmp_path, name, b"neither a zip nor a workbook", mapping=BODY)
        assert texts == [] and rejections == {None: "malformed_spreadsheet"}


@pytest.mark.parametrize("name, module", [("book.xlsx", "openpyxl"), ("book.xls", "xlrd"), ("doc.pdf", "pypdf")])
def test_missing_optional_library_is_reported_not_skipped(tmp_path, monkeypatch, name, module):
    """I1: a format whose reader is not installed is a rejection with a reason."""
    monkeypatch.setitem(sys.modules, module, None)  # makes `import <module>` raise ImportError
    texts, rejections = ingest(tmp_path, name, b"irrelevant", mapping=BODY)
    assert texts == [] and rejections == {None: "extractor_unavailable"}


# ------------------------------------------------------------------------- all together


def test_mixed_formats_are_deterministic_and_fully_accounted_for(tmp_path):
    """I1, I2, I8 across every format."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "report.docx").write_bytes(make_docx(paragraph("word text")))
    (raw / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
    (raw / "article.xml").write_text(ARTICLE, encoding="utf-8")
    (raw / "table.csv").write_text(CSV, encoding="utf-8")
    (raw / "book.xls").write_bytes(make_xls())
    make_xlsx(raw / "book.xlsx")
    sources = [Source(path, license="CC-BY-4.0", mapping=BODY if path.suffix in (".csv", ".xls", ".xlsx") else None)
               for path in sorted(raw.iterdir())]  # fmt: skip
    first = convert(sources, tmp_path / "out1")
    second = convert(list(reversed(sources)), tmp_path / "out2")
    assert first.manifest.id == second.manifest.id
    assert first.discovered == 6 and first.converted == 5
    assert [r.reason for r in first.rejections if r.locator is None] == ["needs_conversion"]
    assert first.records == 1 + 1 + 3 + 2 + 2
    verify_manifest(first.manifest, tmp_path / "out1")


def test_a_directory_source_takes_every_file_under_it(tmp_path):
    raw = tmp_path / "raw"
    (raw / "nested").mkdir(parents=True)
    (raw / "a.txt").write_text("top level", encoding="utf-8")
    (raw / "nested" / "b.md").write_text("# nested", encoding="utf-8")
    report = convert([Source(raw, license="CC0-1.0")], tmp_path / "out")
    paths = sorted(r["source"]["path"] for r in read_records(report.manifest, tmp_path / "out"))
    assert report.discovered == 2 and paths == ["a.txt", "nested/b.md"]
