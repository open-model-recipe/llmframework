"""§5 I21: a source may be an archive. What is in it is read as the files of a folder
would be, so a download is converted as it arrived: documents in a .zip, the Project
Gutenberg texts in their .tar, a Stack Exchange dump in its .7z."""

import io
import subprocess
import tarfile
import zipfile

import pytest

from llmframework import ingest
from llmframework.cli import main
from llmframework.ingest import NO_SEVEN_ZIP, Source, archive_kind, convert, read_records, seven_zip
from llmframework.manifest import verify_manifest

from test_corpora import CATALOGUE, answer, book, dump, question

needs_seven_zip = pytest.mark.skipif(seven_zip() is None, reason="the 7-Zip program is not installed")


def records(report, out):
    return list(read_records(report.manifest, out))


def zipped(path, files, compression=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", compression) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


def tarred(path, files, mode="w"):
    with tarfile.open(path, mode) as archive:
        for name, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def seven_zipped(path, folder):
    """An archive of what is in ``folder``, made with the 7-Zip program."""
    subprocess.run([seven_zip(), "a", "-bd", str(path), "."], cwd=folder, capture_output=True, check=True)
    return path


PAPERS = {
    "papers/a.txt": "Alpha text here.",
    "papers/notes/b.md": "# Beta\n\nBody of beta.",
    "papers/photo.png": b"\x89PNG",
    "papers/.git/config.txt": "never read",
    "__MACOSX/papers/._a.txt": "never read",
    "papers/rows.jsonl": '{"text": "one"}\n{"nope": 1}\n',
}


# --------------------------------------------------------------------- ordinary documents


def test_an_archive_is_known_by_its_name():
    assert [archive_kind(name) for name in ("a.zip", "A.ZIP", "b.7z", "c.tar", "c.tar.gz", "c.tgz", "c.tar.bz2", "c.tar.xz")] == [
        "zip", "zip", "7z", "tar", "tar", "tar", "tar", "tar",
    ]  # fmt: skip
    assert [archive_kind(name) for name in ("a.txt", "a.gz", "a.docx", "zip")] == [None] * 4


@pytest.mark.parametrize("make, name", [(zipped, "papers.zip"), (tarred, "papers.tar")])
def test_the_files_in_an_archive_are_read_as_the_files_of_a_folder_are(tmp_path, make, name):
    report = convert([Source(make(tmp_path / name, PAPERS), license="MIT")], tmp_path / "out")
    found = records(report, tmp_path / "out")
    assert [record["text"] for record in found] == ["Alpha text here.", "# Beta\n\nBody of beta.", "one"]
    # Each record says which file of the archive it came from.
    assert [record["source"]["item"] for record in found] == ["papers/a.txt", "papers/notes/b.md", "papers/rows.jsonl, line 1"]
    assert {record["source"]["path"] for record in found} == {name}
    # A file with no reader, and a bad record, are rejected by name; hidden folders are not read at all.
    assert [(rejection.locator, rejection.reason) for rejection in report.rejections] == [
        ("papers/photo.png", "unsupported_format"), ("papers/rows.jsonl, line 2", "missing_mapping"),
    ]  # fmt: skip
    assert (report.discovered, report.converted) == (1, 1), "the archive is one input file (I1)"
    verify_manifest(report.manifest, tmp_path / "out")  # raises if a shard is not what the manifest says


def test_a_compressed_tar_is_read_and_the_same_archive_gives_the_same_manifest(tmp_path):
    archive = tarred(tmp_path / "papers.tar.gz", PAPERS, "w:gz")
    first = convert([Source(archive, license="MIT")], tmp_path / "one")
    again = convert([Source(archive, license="MIT")], tmp_path / "two")
    assert first.records == 3 and first.manifest.id == again.manifest.id


def test_an_archive_in_a_folder_is_read_with_the_files_beside_it(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "loose.txt").write_text("A loose file.", encoding="utf-8")
    zipped(tmp_path / "raw" / "more.zip", {"inside.txt": "A packed file."})
    report = convert([Source(tmp_path / "raw", license="MIT")], tmp_path / "out")
    assert sorted(record["text"] for record in records(report, tmp_path / "out")) == ["A loose file.", "A packed file."]


def test_long_documents_in_an_archive_are_split_like_any_other(tmp_path):
    text = "\n\n".join(f"Paragraph {number} " + "word " * 60 for number in range(20))
    report = convert([Source(zipped(tmp_path / "book.zip", {"book.txt": text}), license="MIT")], tmp_path / "out", max_chars=1000)
    found = records(report, tmp_path / "out")
    assert len(found) > 1 and all(len(record["text"]) <= 1000 for record in found)
    assert {record["source"]["item"] for record in found} == {"book.txt"} and found[0]["source"]["parts"] == len(found)


def test_an_archive_with_nothing_readable_a_broken_one_and_one_inside_another_are_rejected(tmp_path):
    zipped(tmp_path / "hidden.zip", {".git/a.txt": "x"})
    (tmp_path / "broken.zip").write_bytes(b"PK\x03\x04 this is not a zip archive")
    zipped(tmp_path / "outer.zip", {"inner.zip": b"PK", "a.txt": "Read."})
    report = convert([Source(tmp_path / name, license="MIT") for name in ("hidden.zip", "broken.zip", "outer.zip")], tmp_path / "out")
    assert {(rejection.source.rsplit("\\", 1)[-1].rsplit("/", 1)[-1], rejection.locator, rejection.reason) for rejection in report.rejections} == {
        ("hidden.zip", None, "nothing_to_read"), ("broken.zip", None, "malformed_archive"), ("outer.zip", "inner.zip", "unsupported_format"),
    }  # fmt: skip
    assert report.discovered == 3 and report.converted == 1


def test_a_file_in_an_archive_that_needs_a_password_is_rejected_and_the_rest_is_read(tmp_path, monkeypatch):
    archive = zipped(tmp_path / "mixed.zip", {"locked.txt": "secret", "open.txt": "Read."})
    opened = zipfile.ZipFile.open

    def refuse(self, name, *arguments, **named):
        if getattr(name, "filename", name) == "locked.txt":
            raise RuntimeError("File 'locked.txt' is encrypted, password required for extraction")
        return opened(self, name, *arguments, **named)

    monkeypatch.setattr(zipfile.ZipFile, "open", refuse)
    report = convert([Source(archive, license="MIT")], tmp_path / "out")
    assert [(rejection.locator, rejection.reason) for rejection in report.rejections] == [("locked.txt", "encrypted")]
    assert [record["text"] for record in records(report, tmp_path / "out")] == ["Read."]


# ----------------------------------------------------------------------------- 7-Zip


@needs_seven_zip
def test_a_7z_archive_of_documents_is_read(tmp_path):
    folder = tmp_path / "papers"
    (folder / "notes").mkdir(parents=True)
    (folder / "a.txt").write_text("Alpha text here.", encoding="utf-8")
    (folder / "notes" / "b.md").write_text("# Beta", encoding="utf-8")
    report = convert([Source(seven_zipped(tmp_path / "papers.7z", folder), license="MIT")], tmp_path / "out")
    assert [(record["text"], record["source"]["item"]) for record in records(report, tmp_path / "out")] == [
        ("Alpha text here.", "a.txt"), ("# Beta", "notes/b.md"),
    ]  # fmt: skip


def test_without_the_7zip_program_a_7z_archive_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "seven_zip", lambda: None)
    (tmp_path / "dump.7z").write_bytes(b"7z\xbc\xaf\x27\x1c")
    with pytest.raises(ValueError) as refused:
        convert([Source(tmp_path / "dump.7z", license="MIT")], tmp_path / "out")
    assert str(refused.value) == NO_SEVEN_ZIP and "7-Zip" in NO_SEVEN_ZIP and "unpack" in NO_SEVEN_ZIP
    assert not (tmp_path / "out").exists()


# ----------------------------------------------------------------------- the collections


def site(tmp_path):
    return dump(tmp_path / "site", question(1, AcceptedAnswerId=2), answer(2, 1, 5), question(3), answer(4, 3, 2), answer(5, 3, -4))


def stack(source, out, **options):
    return convert([Source(source, license="CC-BY-SA-4.0", format="stackexchange", options=options)], out)


@pytest.mark.parametrize("kind", ["zip", "tar.gz", pytest.param("7z", marks=needs_seven_zip)])
def test_a_stack_exchange_dump_is_read_from_the_archive_it_is_downloaded_as(tmp_path, kind):
    folder = site(tmp_path)
    (folder / "Users.xml").write_text("<users />", encoding="utf-8")
    posts = (folder / "Posts.xml").read_bytes()
    archive = tmp_path / f"site.{kind}"
    if kind == "zip":
        zipped(archive, {"Users.xml": "<users />", "Posts.xml": posts})
    elif kind == "tar.gz":
        tarred(archive, {"site/Users.xml": "<users />", "site/Posts.xml": posts}, "w:gz")
    else:
        seven_zipped(archive, folder)
    unpacked = stack(folder, tmp_path / "unpacked")
    packed = stack(archive, tmp_path / "packed")
    strip = lambda record: (record["messages"], record["source"]["item"])  # noqa: E731
    assert [strip(record) for record in records(packed, tmp_path / "packed")] == [strip(record) for record in records(unpacked, tmp_path / "unpacked")]
    assert packed.records == 2 and packed.rejections == ()
    pairs = stack(archive, tmp_path / "pairs", records="preferences")
    assert [record["source"]["item"] for record in records(pairs, tmp_path / "pairs")] == ["question 3, answer 4, rejected answer 5"]


def test_an_archive_without_posts_xml_is_refused_and_one_cut_short_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no Posts.xml here"):
        stack(zipped(tmp_path / "other.zip", {"Users.xml": "<users />"}), tmp_path / "out")
    whole = zipped(tmp_path / "whole.zip", {"Posts.xml": (site(tmp_path) / "Posts.xml").read_bytes() * 1})
    data = whole.read_bytes()
    # Damage the compressed data, leaving the directory at the end of the archive intact.
    (tmp_path / "cut.zip").write_bytes(data[:40] + bytes(len(data[40:120])) + data[120:])
    report = stack(tmp_path / "cut.zip", tmp_path / "cut")
    assert [(rejection.locator, rejection.reason) for rejection in report.rejections] in (
        [(None, "malformed_archive")], [(None, "malformed_xml")],
    )  # fmt: skip
    assert report.records == 0


def test_a_folder_holding_only_the_downloaded_archive_is_enough(tmp_path):
    """The folder a download landed in: the archive of texts, the catalogue beside it, and
    an archive this converter has no use for."""
    library = tmp_path / "gutenberg"
    library.mkdir()
    tarred(library / "txt-files.tar", {
        "cache/epub/1342/pg1342.txt": book(),
        "cache/epub/11/pg11.txt": book(11, "Alice's Adventures in Wonderland"),
        "cache/epub/99/pg99.txt": "No markers at all. " * 50,
    })  # fmt: skip
    tarred(library / "rdf-files.tar", {"cache/epub/11/pg11.rdf": "<rdf />"})
    (library / "pg_catalog.csv").write_text(CATALOGUE, encoding="utf-8")
    report = convert([Source(library, license="LicenseRef-public-domain", format="gutenberg", options={"language": "en"})], tmp_path / "out")
    found = records(report, tmp_path / "out")
    assert [record["source"]["item"].split(" ", 1)[0] for record in found] == ["pg:1342", "pg:11"]
    assert {record["source"]["path"] for record in found} == {"txt-files.tar"}
    assert "PROJECT GUTENBERG" not in "".join(record["text"] for record in found).upper()
    assert [(rejection.locator, rejection.reason) for rejection in report.rejections] == [("cache/epub/99/pg99.txt", "no_gutenberg_markers")]
    assert report.discovered == 1, "rdf-files.tar holds nothing this converter reads"


def test_unpacked_texts_are_used_in_place_of_the_archive_beside_them(tmp_path):
    library = tmp_path / "gutenberg"
    library.mkdir()
    (library / "pg1342.txt").write_text(book(), encoding="utf-8")
    tarred(library / "txt-files.tar", {"pg1342.txt": book(), "pg11.txt": book(11, "Alice")})
    report = convert([Source(library, license="LicenseRef-public-domain", format="gutenberg")], tmp_path / "out")
    assert report.discovered == 1 and report.records == 1, "no book twice"


def test_the_documentation_of_a_repository_is_read_from_its_archive(tmp_path):
    page = "# Guide\n\n" + "How to use the thing, at some length. " * 5
    archive = zipped(tmp_path / "project-main.zip", {
        "project-main/docs/guide.md": page,
        "project-main/docs/api.rst": "API\n===\n\n" + "What each call does, at some length. " * 5,
        "project-main/LICENSE.txt": "Permission is hereby granted " * 20,
        "project-main/src/main.py": "print('not documentation')",
        "project-main/.github/workflows/notes.md": page,
    })  # fmt: skip
    report = convert([Source(archive, license="MIT", format="docs")], tmp_path / "out")
    assert [record["source"]["item"] for record in records(report, tmp_path / "out")] == ["project-main/docs/guide.md", "project-main/docs/api.rst"]
    assert report.left_out == {"not_documentation": 1} and report.rejections == ()


# ------------------------------------------------------------------------ the command


def test_the_command_takes_an_archive_wherever_it_is(tmp_path, capsys):
    elsewhere = tmp_path / "downloads" / "deep"
    elsewhere.mkdir(parents=True)
    archive = zipped(elsewhere / "papers.zip", PAPERS)
    assert main(["convert", str(archive), "--license", "MIT", "--out", str(tmp_path / "data")]) == 0
    said = capsys.readouterr().out
    assert "Converted 1 of 1 files into 3 records." in said and "papers/photo.png" in said and "unsupported_format" in said


def test_help_says_a_source_may_be_a_file_a_folder_or_an_archive(capsys):
    with pytest.raises(SystemExit):
        main(["convert", "--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert "a file, a folder" in said and ".zip" in said and ".7z" in said
