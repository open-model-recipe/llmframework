"""§5 I15–I17: long documents become records a stage can train on whole, PDF text is
cleaned of what the page layout added, and files that read badly are named."""

import json

import pytest

from conftest import make_docx, make_pdf_pages
from llmframework.cli import cut_records, main
from llmframework.ingest import (
    DEFAULT_MAX_CHARS,
    Source,
    _pdf_notices,
    clean_pages,
    convert,
    normalise,
    read_records,
    split_text,
)
from llmframework.manifest import verify_manifest
from llmframework.run import Dataset

SENTENCE = "The quick brown fox jumps over the lazy dog near the bank of the river."


def paragraphs(count, sentences=6, start=0):
    return [" ".join(f"{SENTENCE[:-1]} {start + index}-{each}." for each in range(sentences)) for index in range(count)]


def records(report, out):
    return list(read_records(report.manifest, out))


# ------------------------------------------------------------------ I15: splitting


def test_a_short_text_is_one_piece_and_no_limit_never_splits():
    assert split_text("short", 3000) == ["short"]
    long = "\n\n".join(paragraphs(40))
    assert split_text(long, 0) == [long] and len(split_text(long, 3000)) > 1


def test_pieces_end_at_paragraphs_and_lose_nothing():
    text = "\n\n".join(paragraphs(40))
    pieces = split_text(text, 3000)
    assert "\n\n".join(pieces) == text, "only the blank line at each division is dropped"
    assert all(len(piece) <= 3000 for piece in pieces)
    assert all(piece.endswith(".") and piece.startswith("The quick") for piece in pieces)
    assert split_text(text, 3000) == pieces, "the same text and limit give the same pieces"


def test_pieces_are_of_similar_size():
    """A document just over the limit is two halves, not a full piece and a few words."""
    text = "\n\n".join(paragraphs(8))  # a little over 3000 characters
    sizes = [len(piece) for piece in split_text(text, 3000)]
    assert 3000 < len(text) < 4000 and len(sizes) == 2 and min(sizes) > 0.8 * max(sizes)
    many = [len(piece) for piece in split_text("\n\n".join(paragraphs(200)), 3000)]
    assert min(many) > 0.7 * max(many)


def test_a_paragraph_longer_than_the_limit_is_divided_at_sentence_ends():
    text = " ".join(paragraphs(1, sentences=120))
    pieces = split_text(text, 3000)
    assert " ".join(pieces) == text and len(pieces) > 2
    assert all(piece.endswith(".") and len(piece) <= 3000 for piece in pieces)


def test_one_paragraph_to_a_line_is_divided_at_paragraph_ends_first():
    """HTML and Word text has one paragraph to a line: a piece ends with a whole paragraph,
    and a heading, which ends no sentence, stays with the text under it."""
    lines = []
    for index, paragraph in enumerate(paragraphs(40)):
        lines += ([f"Section {index // 4}"] if index % 4 == 0 else []) + [paragraph]
    text = "\n".join(lines)
    pieces = split_text(text, 3000)
    assert "\n".join(pieces) == text
    assert all(piece.endswith(".") for piece in pieces), "no piece ends with a heading"
    assert all(piece.split("\n")[-1] in lines for piece in pieces), "no paragraph is divided"


def test_text_with_no_sentences_is_divided_at_lines_then_spaces_then_anywhere():
    code = "\n".join(f"value_{index} = compute(index_{index})" for index in range(400))
    pieces = split_text(code, 3000)
    assert "\n".join(pieces) == code and all(len(piece) <= 3000 for piece in pieces)
    words = " ".join(["word"] * 3000)
    assert " ".join(split_text(words, 3000)) == words
    solid = "x" * 7000
    assert "".join(split_text(solid, 3000)) == solid and max(map(len, split_text(solid, 3000))) == 3000


def test_text_without_spaces_between_sentences_is_divided_at_sentence_ends():
    text = "日本語の文です。" * 1000
    pieces = split_text(text, 3000)
    assert "".join(pieces) == text and all(piece.endswith("。") and len(piece) <= 3000 for piece in pieces)


def test_a_markdown_heading_stays_with_the_text_under_it():
    text = normalise("# One\n\n" + "\n\n".join(paragraphs(6)) + "\n\n## Two\n\n" + "\n\n".join(paragraphs(6, start=50)))
    pieces = split_text(text, 3000)
    assert [piece.split("\n")[0] for piece in pieces if piece.startswith("#")] == ["# One", "## Two"]
    assert not any(piece.rstrip().endswith("## Two") for piece in pieces)


@pytest.fixture()
def long_files(tmp_path):
    """The same long document as text, Markdown, HTML and Word, a short one, and a long conversation."""
    raw = tmp_path / "raw"
    raw.mkdir()
    body = paragraphs(60)
    (raw / "book.txt").write_text("\n\n".join(body), encoding="utf-8")
    (raw / "book.md").write_text("# A Book\n\n" + "\n\n".join(body), encoding="utf-8")
    (raw / "book.html").write_text("<html><body><h1>A Book</h1>" + "".join(f"<p>{each}</p>" for each in body) + "</body></html>", encoding="utf-8")  # fmt: skip
    (raw / "book.docx").write_bytes(make_docx("".join(f"<w:p><w:r><w:t>{each}</w:t></w:r></w:p>" for each in body)))
    (raw / "note.txt").write_text("A short note.", encoding="utf-8")
    chat = [{"role": "user", "content": " ".join(body[:20])}, {"role": "assistant", "content": " ".join(body[20:40])}]
    (raw / "chat.jsonl").write_text(json.dumps({"messages": chat}) + "\n" + json.dumps({"text": " ".join(body)}) + "\n", encoding="utf-8")  # fmt: skip
    return raw, body


def test_long_documents_of_every_kind_become_records_that_fit(long_files, tmp_path):
    """I15: text, Markdown, HTML and Word files, and a long text field, are split; nothing is lost."""
    raw, body = long_files
    report = convert([Source(raw, license="MIT")], tmp_path / "out")
    found = records(report, tmp_path / "out")
    verify_manifest(report.manifest, tmp_path / "out")
    for name in ("book.txt", "book.md", "book.html", "book.docx", "chat.jsonl"):
        parts = [record for record in found if record["source"]["path"] == name and "text" in record]
        assert len(parts) >= 5, name
        assert all(len(record["text"]) <= DEFAULT_MAX_CHARS for record in parts)
        assert [record["source"]["part"] for record in parts] == list(range(1, len(parts) + 1))
        assert {record["source"]["parts"] for record in parts} == {len(parts)}
        whole = " ".join(" ".join(record["text"].split()) for record in parts)
        assert all(paragraph in whole for paragraph in body), f"{name}: every paragraph is still there, whole"
    assert len({record["id"] for record in found}) == len(found)
    assert report.split == 5 and report.longest <= DEFAULT_MAX_CHARS and report.records == len(found)


def test_what_is_not_long_and_what_is_not_text_is_left_as_it_was(long_files, tmp_path):
    """A short document is the record it always was, and a conversation is never split."""
    raw, _ = long_files
    split = records(convert([Source(raw, license="MIT")], tmp_path / "split"), tmp_path / "split")
    whole = records(convert([Source(raw, license="MIT")], tmp_path / "whole", max_chars=0), tmp_path / "whole")
    note = [next(record for record in each if record["source"]["path"] == "note.txt") for each in (split, whole)]
    assert note[0] == note[1] and "part" not in note[0]["source"]
    chats = [[record for record in each if "messages" in record] for each in (split, whole)]
    assert chats[0] == chats[1] and len(chats[0]) == 1
    assert len(whole) == 7 and max(len(record["text"]) for record in whole if "text" in record) > 20000


def test_the_manifest_says_how_the_text_was_split_only_where_it_was(long_files, tmp_path):
    """I2, I15: the limit is part of what was done, so it is recorded and changes the manifest id;
    a conversion in which nothing was long is the one it was before."""
    raw, _ = long_files
    first = convert([Source(raw, license="MIT")], tmp_path / "a")
    again = convert([Source(raw, license="MIT")], tmp_path / "b")
    other = convert([Source(raw, license="MIT")], tmp_path / "c", max_chars=1500)
    assert first.manifest.id == again.manifest.id != other.manifest.id
    assert first.manifest.shards[0].lineage["split"] == {"max_chars": 3000, "version": "1"}
    short = [convert([Source(raw / "note.txt", license="MIT")], tmp_path / name, max_chars=limit) for name, limit in (("d", 3000), ("e", 0))]
    assert short[0].manifest.id == short[1].manifest.id and "split" not in short[0].manifest.shards[0].lineage


# ------------------------------------------------------------------ I16: PDF text


def word(number):
    """A different word for each page, in letters: what repeats from page to page must be the layout's alone."""
    return "".join("abcdefghij"[int(digit)] for digit in str(number)) + "o"


def book_pages(count=12):
    """Pages as a PDF gives them: a running title and a page number that swap sides, a chapter
    heading now and then, a hyphenated word, a page that ends mid-sentence, and a footer."""
    pages = []
    for number in range(1, count + 1):
        head = ["The Long Book", str(number)] if number % 2 else [str(number), "A Chapter Title"]
        chapter = [f"Chapter {number // 4 + 1}"] if number % 4 == 1 else []
        body = [f"Page {number} begins with a sentence of its own.", "Its second line ends with a hyphen-",
                f"ated word and carries on to the end of line {number}.",
                *(f"Line {line} of the page about {word(number)} says a little more about it." for line in range(4)),
                f"The last line about {word(number)} is cut off and"]  # fmt: skip
        pages.append("\n".join(head + chapter + body + [f"Page {number} of {count}"]))
    return pages


def test_running_headers_footers_and_page_numbers_are_removed():
    text = clean_pages(book_pages())
    assert "The Long Book" not in text and "A Chapter Title" not in text and " of 12" not in text
    assert not any(line.strip().isdigit() for line in text.split("\n"))
    for number in range(1, 13):
        assert f"Page {number} begins with a sentence of its own." in text


def test_a_heading_that_recurs_once_a_chapter_is_kept():
    """"Chapter 1", "Chapter 2" have the same shape at the top of a page, but only once in several pages."""
    text = clean_pages(book_pages())
    assert [line for line in text.split("\n") if line.startswith("Chapter")] == ["Chapter 1", "Chapter 2", "Chapter 3"]


def test_a_word_hyphenated_at_a_line_end_is_joined_and_a_real_hyphen_is_kept():
    text = clean_pages(book_pages())
    assert "hyphenated word" in text and "hyphen-" not in text
    assert clean_pages(["A well-known fact, and a co-\nOperative with a capital stays."]) == "A well-known fact, and a co-\nOperative with a capital stays."
    assert clean_pages(["soft\u00adhyphens are re\u00ad\nmoved"]) == "softhyphens are removed"
    assert clean_pages(["a range of 10-\n20 items"]) == "a range of 10-\n20 items", "a number is not a broken word"


def test_a_page_that_ends_mid_sentence_runs_on_and_one_that_ends_a_sentence_ends_a_paragraph():
    text = clean_pages(book_pages())
    assert "The last line about bo is cut off and\nPage 2 begins" in text
    assert clean_pages(["One page ends here.", "The next begins."]) == "One page ends here.\n\nThe next begins."


def test_a_short_document_keeps_every_line():
    """Two pages cannot show what repeats: nothing is taken for a header."""
    assert clean_pages(["Title\nSame line\nBody one.", "Title\nSame line\nBody two."]).count("Title") == 2


def test_a_pdf_book_is_cleaned_and_split_into_records(tmp_path):
    """I15, I16 end to end, through a real PDF."""
    raw = tmp_path / "book.pdf"
    raw.write_bytes(make_pdf_pages([page.split("\n") for page in book_pages(60)]))
    report = convert([Source(raw, license="CC-BY-4.0")], tmp_path / "out")
    found = records(report, tmp_path / "out")
    assert len(found) >= 3 and all(len(record["text"]) <= DEFAULT_MAX_CHARS for record in found)
    text = "\n".join(record["text"] for record in found)
    assert "The Long Book" not in text and "hyphenated word" in text and "Chapter 15" in text
    assert all(f"Page {number} begins with a sentence of its own." in text for number in range(1, 61))
    assert found[0]["source"]["extractor_version"].startswith("2+pypdf-") and not report.notices
    assert all(record["text"].endswith(".") for record in found[:-1]), "a record ends with a sentence"


# ------------------------------------------------------------------ I17: notices


def test_a_pdf_with_pages_that_have_no_text_is_converted_and_named(tmp_path):
    raw = tmp_path / "part-scanned.pdf"
    raw.write_bytes(make_pdf_pages([["A page with a sentence of text on it."], [], [], ["Another page with text."]]))
    report = convert([Source(raw, license="MIT")], tmp_path / "out")
    assert report.converted == 1 and not report.rejections
    (notice,) = [notice for notice in report.notices if notice.reason == "pages_without_text"]
    assert notice.source == str(raw) and "2 of 4 pages" in notice.detail
    assert {notice.reason for notice in report.notices} == {"pages_without_text"}


def test_a_pdf_with_very_little_text_on_its_pages_is_named(tmp_path):
    raw = tmp_path / "slides.pdf"
    raw.write_bytes(make_pdf_pages([[f"Slide {word(number)}"] for number in range(1, 6)]))
    report = convert([Source(raw, license="MIT")], tmp_path / "out")
    assert [notice.reason for notice in report.notices] == ["little_text"] and report.converted == 1


@pytest.mark.parametrize(
    "text, reason",
    [
        ("T h i s t e x t w a s r e a d l e t t e r b y l e t t e r " * 5, "spaced_letters"),
        ("Words \ufffd\ufffd\ufffd and (cid:12)(cid:13) more \ue000\ue001 text " * 5, "garbled_text"),
    ],
)
def test_text_that_was_read_badly_is_named(text, reason):
    assert reason in {notice.reason for notice in _pdf_notices([text], text)}


def test_ordinary_text_raises_no_notice():
    pages = ["\n".join(paragraphs(3))] * 5
    assert list(_pdf_notices(pages, "\n\n".join(pages))) == []


# ------------------------------------------------------------------ the command line


def test_the_convert_command_says_what_it_split_and_what_to_check(long_files, tmp_path, capsys):
    raw, _ = long_files
    (raw / "scan.pdf").write_bytes(make_pdf_pages([["A page with a sentence of text on it."], [], [], ["More."]]))
    assert main(["convert", str(raw), "--license", "MIT", "--out", str(tmp_path / "out")]) == 0
    printed = capsys.readouterr().out
    assert "5 long document(s) were split" in printed and "The longest text record is" in printed
    assert "Check these files" in printed and "pages_without_text" in printed and "scan.pdf" in printed

    assert main(["convert", str(raw), "--license", "MIT", "--out", str(tmp_path / "small"), "--max-chars", "1000", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["longest_record_chars"] <= 1000 and result["records_split"] == 5 and result["notices"][0]["source"].endswith("scan.pdf")

    assert main(["convert", str(raw), "--license", "MIT", "--out", str(tmp_path / "whole"), "--max-chars", "0", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["records_split"] == 0
    assert main(["convert", str(raw), "--license", "MIT", "--out", str(tmp_path / "bad"), "--max-chars", "-5"]) == 2


def test_training_is_told_how_many_records_a_stage_would_cut(long_files, tmp_path):
    """What is cut is said, not left to be found out: records well over a stage's context are counted."""
    raw, _ = long_files
    whole = convert([Source(raw / "book.txt", license="MIT")], tmp_path / "whole", max_chars=0)
    split = convert([Source(raw / "book.txt", license="MIT")], tmp_path / "split")
    assert cut_records(Dataset(whole.manifest, tmp_path / "whole"), 1024) == (1, 1)
    over, total = cut_records(Dataset(split.manifest, tmp_path / "split"), 1024)
    assert over == 0 and total == split.records > 5
    assert cut_records(Dataset(split.manifest, tmp_path / "split"), 256)[0] == total
