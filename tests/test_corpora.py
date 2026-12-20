"""§5 I18–I20: collections that have a converter of their own. A Stack Exchange dump
becomes conversations or preferences, Project Gutenberg texts become the books alone,
and the documentation files of Git repositories become text."""

import json
from xml.sax.saxutils import quoteattr

import pytest

from llmframework import corpora
from llmframework.cli import main
from llmframework.corpora import gutenberg_book, html_to_markdown, unwrap
from llmframework.ingest import CORPORA, FORMATS, Reject, Source, convert, read_records, sgml_text
from llmframework.manifest import verify_manifest


def records(report, out):
    return list(read_records(report.manifest, out))


def run(*arguments):
    return main([str(argument) for argument in arguments])


# ------------------------------------------------------------------ HTML to readable text


def test_code_blocks_keep_every_space_and_line_and_name_their_language():
    markup = (
        '<p>Use a <code>for</code> loop &amp; an <strong>index</strong>:</p>\n'
        '<pre class="lang-py prettyprint-override"><code>for x in xs:\n    if x &lt; 3:\n        print(x)\n</code></pre>'
        "<p>Then   run\nit.</p>"
    )
    assert html_to_markdown(markup) == (
        "Use a `for` loop & an index:\n\n```py\nfor x in xs:\n    if x < 3:\n        print(x)\n```\n\nThen run it."
    )


def test_headings_lists_and_table_rows_are_marked():
    markup = (
        "<h2>Steps</h2><ol><li>Install</li><li>Run<ul><li>fast</li></ul></li></ol>"
        "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>"
    )
    assert html_to_markdown(markup) == "## Steps\n\n1. Install\n2. Run\n  - fast\n\n| a | b |\n| 1 | 2 |"


def test_links_keep_their_words_and_scripts_and_chosen_classes_are_left_out():
    markup = '<p>See <a href="https://example.org/x">the manual</a>.</p><script>alert(1)</script><div class="ad"><p>Buy</p></div><p>End</p>'
    assert html_to_markdown(markup, skip_classes=("ad",)) == "See the manual.\n\nEnd"


def test_code_that_holds_a_fence_gets_a_longer_one_and_an_unclosed_block_is_still_code():
    assert html_to_markdown("<pre>```\nx\n```</pre>") == "````\n```\nx\n```\n````"
    assert html_to_markdown("<p>a</p><pre>  b\n  c") == "a\n\n```\n  b\n  c\n```"


# ------------------------------------------------------------------ I18: Stack Exchange


def row(**fields):
    return "  <row " + " ".join(f"{name}={quoteattr(str(value))}" for name, value in fields.items()) + " />"


def question(number, title="How?", body="<p>Why?</p>", **more):
    return row(Id=number, PostTypeId=1, Title=title, Body=body, Score=more.pop("Score", 1), **more)


def answer(number, parent, score, body=None):
    return row(Id=number, PostTypeId=2, ParentId=parent, Score=score, Body=body or f"<p>Answer {number}.</p>")


def dump(folder, *rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Posts.xml").write_text('<?xml version="1.0" encoding="utf-8"?>\n<posts>\n' + "\n".join(rows) + "\n</posts>\n", encoding="utf-8")
    return folder


def stack(tmp_path, *rows, out="out", **options):
    source = Source(dump(tmp_path / "stackoverflow.com", *rows), "CC-BY-SA-4.0", None, "stackexchange", options)
    report = convert([source], tmp_path / out)
    return report, records(report, tmp_path / out)


POSTS = (
    question(1, "How do I reverse a list?", '<p>I have <code>xs</code>.</p><pre class="lang-py"><code>xs = [1, 2]\n</code></pre>',
             AcceptedAnswerId=3, Tags="|python|list|"),
    answer(2, 1, -2, "<p>Sort it.</p>"),
    answer(3, 1, 7, "<p>Slice it:</p><pre><code>xs[::-1]</code></pre>"),
    answer(4, 1, 25, "<p>Call <code>xs.reverse()</code>.</p>"),
)  # fmt: skip


def test_a_question_and_its_accepted_answer_are_a_conversation(tmp_path):
    """I18: the asker's choice comes before the vote, when it meets the score asked for."""
    report, (record,) = stack(tmp_path, *POSTS)
    assert record["messages"] == [
        {"role": "user", "content": "How do I reverse a list?\n\nI have `xs`.\n\n```py\nxs = [1, 2]\n```"},
        {"role": "assistant", "content": "Slice it:\n\n```\nxs[::-1]\n```"},
    ]
    assert record["source"]["item"] == "question 1, answer 3", "the posts can be found again, and credited"
    assert record["source"]["path"] == "Posts.xml" and record["source"]["license"] == "CC-BY-SA-4.0"
    assert (report.discovered, report.converted, report.rejections) == (1, 1, ())
    verify_manifest(report.manifest, tmp_path / "out")


def test_without_an_accepted_answer_the_best_scored_one_is_used(tmp_path):
    _, (record,) = stack(tmp_path, question(1), answer(2, 1, 3), answer(3, 1, 9), answer(4, 1, 9))
    assert record["source"]["item"] == "question 1, answer 3", "of two with the same score, the earlier"


def test_an_accepted_answer_below_the_score_asked_for_gives_way_to_a_better_one(tmp_path):
    _, (record,) = stack(tmp_path, question(1, AcceptedAnswerId=2), answer(2, 1, 0), answer(3, 1, 4))
    assert record["source"]["item"] == "question 1, answer 3"


def test_what_the_options_leave_out_is_counted_not_rejected(tmp_path):
    report, written = stack(
        tmp_path,
        *POSTS,
        question(10, ClosedDate="2020-01-01T00:00:00.000"), answer(11, 10, 9),
        question(20),
        question(30), answer(31, 30, 0),
        row(Id=40, PostTypeId=5, Body="<p>A tag wiki.</p>"),
        question(1000000001, "Artificial"), answer(1000000010, 1000000001, 99),
    )  # fmt: skip
    assert len(written) == 1
    assert report.left_out == {"artificial_post": 2, "closed": 1, "no_good_answer": 1, "unanswered": 1}
    assert report.rejections == () and report.passed_over == 0


def test_closed_questions_other_scores_and_tags_are_options(tmp_path):
    posts = (
        question(1, Tags="<c#><linq>", ClosedDate="2020-01-01T00:00:00.000"), answer(2, 1, 0),
        question(3, Tags="|python|"), answer(4, 3, 5),
        question(5, Tags="|rust|"), answer(6, 5, 5),
    )  # fmt: skip
    report, written = stack(tmp_path, *posts, tags="C#, python", closed="yes", min_score="0")
    assert [record["source"]["item"] for record in written] == ["question 1, answer 2", "question 3, answer 4"]
    assert report.left_out == {"other_tags": 1}, "tags are read in the old <a><b> form and the new |a|b| form"
    assert report.manifest.shards[0].lineage["options"] == {
        "stackexchange": {"records": "conversations", "min_score": 0, "tags": ["c#", "python"], "closed": True,
                          "rejected_score": 0, "gap": 3, "part": "all", "held_out_every": 100}
    }, "I2: what the converter was told is part of what was done"  # fmt: skip


def test_preferences_pair_the_best_answer_with_a_poorly_voted_one(tmp_path):
    """I18: the rejected answer is the lowest scored of those at or below rejected_score
    and at least gap below the chosen one."""
    report, (record,) = stack(tmp_path, *POSTS, question(10), answer(11, 10, 5), answer(12, 10, 3), records="preferences")
    assert record["messages"] == [{"role": "user", "content": "How do I reverse a list?\n\nI have `xs`.\n\n```py\nxs = [1, 2]\n```"}]
    assert (record["chosen"], record["rejected"]) == ("Slice it:\n\n```\nxs[::-1]\n```", "Sort it.")
    assert record["source"]["item"] == "question 1, answer 3, rejected answer 2"
    assert report.left_out == {"no_worse_answer": 1}, "two good answers are not a preference"


def test_the_gap_and_the_rejected_score_decide_what_counts_as_worse(tmp_path):
    posts = (question(1), answer(2, 1, 2), answer(3, 1, 0))
    assert stack(tmp_path, *posts, out="a", records="preferences")[0].left_out == {"no_worse_answer": 1}, "0 is not 3 below 2"
    _, (record,) = stack(tmp_path, *posts, out="b", records="preferences", gap=2)
    assert record["source"]["item"] == "question 1, answer 2, rejected answer 3"
    _, (record,) = stack(tmp_path, question(1), answer(2, 1, 9), answer(3, 1, 4), out="c", records="preferences", rejected_score=4)
    assert record["rejected"] == "Answer 3."


def test_the_questions_divide_into_a_training_part_and_a_held_out_part_that_share_none(tmp_path):
    """I18: a model is judged on questions it was not trained on, from the same dump."""
    rows = [post for number in range(1, 41) for post in (question(number), answer(1000 + number, number, 5))]
    everything, _ = stack(tmp_path, *rows, out="all")
    training, kept = stack(tmp_path, *rows, out="training", part="training", held_out_every=10)
    held_out, apart = stack(tmp_path, *rows, out="held_out", part="held_out", held_out_every=10)
    assert [record["source"]["item"] for record in apart] == [f"question {n}, answer {1000 + n}" for n in (10, 20, 30, 40)]
    assert (training.records, held_out.records, everything.records) == (36, 4, 40)
    assert not {record["id"] for record in kept} & {record["id"] for record in apart}
    assert training.left_out == {"other_part": 4} and held_out.left_out == {"other_part": 36}
    assert stack(tmp_path, *rows, out="default", part="held_out")[0].records == 0, "one in a hundred, unless told"


def test_an_answer_may_come_before_its_question_and_changing_an_option_changes_the_manifest(tmp_path):
    first, (record,) = stack(tmp_path, answer(3, 1, 5), question(1))
    assert record["source"]["item"] == "question 1, answer 3"
    second, _ = stack(tmp_path, answer(3, 1, 5), question(1), out="other", min_score=2)
    assert first.manifest.id != second.manifest.id


def test_an_answer_whose_question_is_not_in_the_file_is_counted(tmp_path):
    report, written = stack(tmp_path, *POSTS, answer(50, 49, 8))
    assert len(written) == 1 and report.left_out == {}, "its question was never asked for"
    report, _ = stack(tmp_path, question(1, body=""), answer(2, 1, 5, "<p> </p>"), out="empty")
    assert report.left_out == {"empty_post": 1} and report.passed_over == 1


def test_a_dump_that_declares_entities_or_is_not_xml_is_rejected(tmp_path):
    """I12 holds for the dump too."""
    folder = tmp_path / "dump"
    folder.mkdir()
    (folder / "Posts.xml").write_text('<!DOCTYPE posts [<!ENTITY a "aaaa">]>\n<posts><row Id="1" PostTypeId="1" Body="&a;"/></posts>', encoding="utf-8")
    report = convert([Source(folder, "CC-BY-SA-4.0", None, "stackexchange")], tmp_path / "a")
    assert [rejection.reason for rejection in report.rejections] == ["unsafe_xml"] and report.records == 0
    (folder / "Posts.xml").write_text("<posts><row Id=", encoding="utf-8")
    report = convert([Source(folder, "CC-BY-SA-4.0", None, "stackexchange")], tmp_path / "b")
    assert [rejection.reason for rejection in report.rejections] == ["malformed_xml"]


def test_only_posts_xml_is_read_and_a_folder_without_one_is_refused(tmp_path):
    folder = dump(tmp_path / "site", *POSTS)
    (folder / "Users.xml").write_text('<users><row Id="1" DisplayName="someone" /></users>', encoding="utf-8")
    report = convert([Source(folder, "CC-BY-SA-4.0", None, "stackexchange")], tmp_path / "out")
    assert report.discovered == 1, "names and votes of users are not training data"
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no Posts.xml here"):
        convert([Source(tmp_path / "empty", "CC-BY-SA-4.0", None, "stackexchange")], tmp_path / "none")


def test_many_posts_are_read_in_parts(tmp_path, monkeypatch):
    """The dump is far larger than memory: nothing depends on holding it."""
    monkeypatch.setattr(corpora, "BATCH", 7)
    monkeypatch.setattr(corpora, "REPORT_EVERY", 50)
    said = []
    monkeypatch.setattr(corpora, "progress", said.append)
    rows = [post for number in range(1, 121) for post in (question(number * 10), answer(number * 10 + 1, number * 10, number % 4))]
    report, written = stack(tmp_path, *rows)
    assert len(written) == 90 and report.left_out == {"no_good_answer": 30}
    assert any("first reading" in line for line in said) and any("second reading" in line for line in said)


# ------------------------------------------------------------------ I19: Project Gutenberg

PARAGRAPH = (
    "It is a truth universally acknowledged, that a single man in possession\n"
    "of a good fortune, must be in want of a wife. However little known the\n"
    "feelings or views of such a man may be on his first entering a\n"
    "neighbourhood, this truth is so well fixed in the minds of others."
)
JOINED = " ".join(PARAGRAPH.split("\n"))
VERSE = "    A verse that is indented\n    keeps its lines as they are"


def book(number=1342, title="Pride and Prejudice", language="English", the="THE", body=None, copyrighted=False):
    notice = "This is a COPYRIGHTED Project Gutenberg eBook, Details Below.\n\n" if copyrighted else ""
    body = body if body is not None else "\n\n".join(["PRIDE AND PREJUDICE", "CHAPTER I.", PARAGRAPH, VERSE, PARAGRAPH, PARAGRAPH, "THE END"])
    return (
        f"\ufeffThe Project Gutenberg eBook of {title}\n\n{notice}This ebook is for the use of anyone anywhere.\n\n"
        f"Title: {title}\n\nAuthor: Jane Austen\n\nRelease date: June 1, 1998 [eBook #{number}]\n\nLanguage: {language}\n\n"
        f"Credits: Some Volunteers\n\n*** START OF {the} PROJECT GUTENBERG EBOOK {title.upper()} ***\n\n\n\n"
        f"Produced by Anonymous Volunteers\n\n\n\n{body}\n\n\n\n"
        f"*** END OF {the} PROJECT GUTENBERG EBOOK {title.upper()} ***\n\nUpdated editions will replace the previous one.\n"
        "Creating the works from print editions not protected by U.S. copyright law means that no one owns a copyright.\n"
    )


CATALOGUE = (
    "Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\n"
    '1342,Text,1998-06-01,Pride and Prejudice,en,"Austen, Jane, 1775-1817",Courtship -- Fiction,PR,\n'
    '9,Text,1998-06-01,"Orgueil et\npréjugés",fr,"Austen, Jane",x,PR,\n'
    "77,Sound,2003-01-01,A Reading,en,Someone,x,PR,\n"
)


def library(tmp_path, books, catalogue=CATALOGUE):
    folder = tmp_path / "gutenberg"
    for name, text in books.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    if catalogue:
        (folder / "pg_catalog.csv").write_text(catalogue, encoding="utf-8")
    return folder


def shelve(tmp_path, books, out="out", catalogue=CATALOGUE, **options):
    report = convert([Source(library(tmp_path, books, catalogue), "LicenseRef-public-domain", None, "gutenberg", options)], tmp_path / out)
    return report, records(report, tmp_path / out)


def test_the_book_is_what_lies_between_the_markers(tmp_path):
    """I19: the notices before and after, and the transcribers' credit, are not the book."""
    report, (record,) = shelve(tmp_path, {"1/3/1342/1342-0.txt": book()})
    text = record["text"]
    assert text.startswith("PRIDE AND PREJUDICE\n\nCHAPTER I.\n\nIt is a truth") and text.endswith("THE END")
    assert "Gutenberg" not in text and "Produced by" not in text and "Updated editions" not in text
    assert record["source"]["item"] == "pg:1342 Pride and Prejudice", "the number in the file's name, the catalogue's title"
    assert record["source"]["path"] == "1/3/1342/1342-0.txt", "paths start at the folder given"
    assert report.discovered == 1, "the catalogue is not a book"
    verify_manifest(report.manifest, tmp_path / "out")


def test_paragraphs_are_joined_and_verse_keeps_its_lines(tmp_path):
    _, (record,) = shelve(tmp_path, {"1342.txt": book()})
    assert JOINED in record["text"] and VERSE in record["text"] and PARAGRAPH not in record["text"]
    _, (record,) = shelve(tmp_path, {"1342.txt": book()}, out="asis", unwrap="no")
    assert PARAGRAPH in record["text"]
    assert unwrap("A short line\nand another") == "A short line\nand another", "lines that short were not wrapped"


def test_the_older_marker_and_older_encoding_are_read(tmp_path):
    folder = library(tmp_path, {"9.txt": book(9, the="THIS")})
    (folder / "10.txt").write_bytes(book(10, title="Café").replace("\ufeff", "").encode("cp1252"))
    report = convert([Source(folder, "LicenseRef-public-domain", None, "gutenberg")], tmp_path / "out")
    items = sorted(record["source"]["item"] for record in records(report, tmp_path / "out"))
    assert items == ["pg:10 Café", "pg:9 Orgueil et préjugés"], "a book the catalogue does not list takes its title from its header"


def test_a_copyrighted_book_and_a_file_without_markers_are_rejected(tmp_path):
    """I19: a work still in copyright says so at its beginning, and is never converted."""
    report, written = shelve(tmp_path, {"1342.txt": book(), "5.txt": book(5, copyrighted=True), "notes.txt": "Just some notes. " * 60})
    assert len(written) == 1
    assert sorted((rejection.source.replace("\\", "/").rsplit("/", 1)[-1], rejection.reason) for rejection in report.rejections) == [
        ("5.txt", "copyrighted"), ("notes.txt", "no_gutenberg_markers")]  # fmt: skip
    with pytest.raises(Reject):
        gutenberg_book("no markers here")


def test_language_length_and_kind_are_options_and_what_they_leave_out_is_counted(tmp_path):
    books = {"1342.txt": book(), "9.txt": book(9), "12.txt": book(12, body="short"), "13.txt": book(13, language="Volapük"),
             "14.txt": book(14, language="French"), "77.txt": book(77)}  # fmt: skip
    report, written = shelve(tmp_path, books, language="EN")
    assert [record["source"]["item"] for record in written] == ["pg:1342 Pride and Prejudice"]
    assert report.left_out == {"language_unknown": 1, "not_a_text": 1, "other_language": 2, "too_short": 1}
    assert (report.discovered, report.converted, report.passed_over, report.rejections) == (6, 1, 5, ())
    report, written = shelve(tmp_path, {}, out="all", min_chars=1)
    assert len(written) == 5 and report.left_out == {"not_a_text": 1}
    assert shelve(tmp_path, {}, out="none", catalogue=None)[0].left_out in ({"too_short": 1}, {"not_a_text": 1, "too_short": 1})


def test_the_catalogue_is_recorded_by_its_content_not_by_where_it_is(tmp_path):
    report, _ = shelve(tmp_path, {"1342.txt": book()})
    kept = report.manifest.shards[0].lineage["options"]["gutenberg"]
    assert len(kept["catalog"]) == 64 and kept["language"] == [] and kept["min_chars"] == 500 and kept["unwrap"] is True
    assert str(tmp_path) not in json.dumps(kept)
    elsewhere = tmp_path / "elsewhere.csv"
    elsewhere.write_text(CATALOGUE.replace("Pride and Prejudice,en", "First Impressions,en"), encoding="utf-8")
    report, (record,) = shelve(tmp_path, {}, out="named", catalog=str(elsewhere))
    assert record["source"]["item"] == "pg:1342 First Impressions"
    with pytest.raises(ValueError, match="no such file"):
        shelve(tmp_path, {}, out="missing", catalog=str(tmp_path / "nowhere.csv"))


def test_a_book_without_a_catalogue_takes_its_title_and_language_from_its_header(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "pg1342.txt").write_text(book(), encoding="utf-8")
    report = convert([Source(folder, "LicenseRef-public-domain", None, "gutenberg", {"language": "en"})], tmp_path / "out")
    (record,) = records(report, tmp_path / "out")
    assert record["source"]["item"] == "pg:1342 Pride and Prejudice"
    assert report.manifest.shards[0].lineage["options"]["gutenberg"]["catalog"] is None


# ------------------------------------------------------------------ I20: documentation files

SGML = """<!-- doc/src/sgml/advanced.sgml -->
<!DOCTYPE chapter PUBLIC "-//OASIS//DTD DocBook V4.2//EN">
<chapter id="tutorial-advanced">
 <title>Advanced Features</title>
 <sect1 id="tutorial-views">
  <title>Views</title>
  <para>
   Refer back to the queries in <xref linkend="tutorial-join"/>.
   Suppose the combined listing is of interest &mdash; you can create
   a <firstterm>view</firstterm> with <command>CREATE VIEW</command>.
  </para>
<programlisting>
CREATE VIEW myview AS
    SELECT name FROM weather
        WHERE a &lt; b;
</programlisting>
  <para>See &also; the <literal>manual</literal>.</para>
 </sect1>
</chapter>
"""

RST = (
    "Django documentation\n====================\n\nEverything you need to know about Django.\n\n"
    ".. code-block:: python\n\n    from django.db import models\n\n    class Poll(models.Model):\n        pass"
)
README = "# PostgreSQL\n\nThis directory contains the source code distribution of the PostgreSQL database.\n\n    make install\n    make check"


def test_sgml_reads_as_the_page_it_builds():
    assert sgml_text(SGML) == (
        "Advanced Features\n\nViews\n\n"
        "Refer back to the queries in . Suppose the combined listing is of interest \u2014 you can create a view with CREATE VIEW.\n\n"
        "```\nCREATE VIEW myview AS\n    SELECT name FROM weather\n        WHERE a < b;\n```\n\n"
        "See the manual."
    )


def repositories(tmp_path):
    root = tmp_path / "source_docs"
    files = {
        "postgres/doc/src/sgml/advanced.sgml": SGML,
        "postgres/README.md": README,
        "postgres/LICENSE.txt": "Permission to use, copy, modify, and distribute this software. " * 5,
        "postgres/.git/description.txt": "Unnamed repository; edit this file to name the repository. " * 4,
        "postgres/src/main.c": "int main(void) { return 0; }\n" * 10,
        "django/docs/index.rst": RST,
        "django/docs/short.txt": "tiny",
        "django/docs/requirements.txt": "sphinx>=4\n" * 30,
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_the_documentation_files_of_repositories_become_text(tmp_path):
    """I20: only the documentation formats are read, nothing under a folder whose name
    begins with a dot, and blank lines and indentation are kept as written."""
    report = convert([Source(repositories(tmp_path), "LicenseRef-mixed", None, "docs")], tmp_path / "out")
    written = {record["source"]["path"]: record for record in records(report, tmp_path / "out")}
    assert sorted(written) == ["django/docs/index.rst", "postgres/README.md", "postgres/doc/src/sgml/advanced.sgml"], (
        "the repository is the first part of the path")
    assert written["django/docs/index.rst"]["text"] == RST and written["postgres/README.md"]["text"] == README
    assert written["postgres/doc/src/sgml/advanced.sgml"]["text"].startswith("Advanced Features\n\nViews\n\nRefer back")
    assert written["postgres/doc/src/sgml/advanced.sgml"]["source"]["extractor"] == "sgml"
    assert report.left_out == {"not_documentation": 2, "too_short": 1}
    assert (report.discovered, report.converted, report.passed_over, report.rejections) == (6, 3, 3, ())
    assert report.manifest.shards[0].lineage["options"] == {"docs": {"min_chars": 100}}


def test_a_repository_alone_in_the_folder_still_names_itself_in_its_paths(tmp_path):
    root = tmp_path / "source_docs"
    (root / "postgres" / "doc").mkdir(parents=True)
    (root / "postgres" / "doc" / "README.md").write_text(README, encoding="utf-8")
    report = convert([Source(root, "PostgreSQL", None, "docs")], tmp_path / "out")
    assert [record["source"]["path"] for record in records(report, tmp_path / "out")] == ["postgres/doc/README.md"]


def test_how_short_a_file_may_be_is_an_option(tmp_path):
    report = convert([Source(repositories(tmp_path), "LicenseRef-mixed", None, "docs", {"min_chars": 1})], tmp_path / "out")
    assert report.records == 4 and report.left_out == {"not_documentation": 2}


def test_a_folder_given_without_a_format_skips_dot_folders_too(tmp_path):
    report = convert([Source(repositories(tmp_path), "LicenseRef-mixed")], tmp_path / "out")
    assert not any(".git" in record["source"]["path"] for record in records(report, tmp_path / "out"))
    assert "unsupported_format" in {rejection.reason for rejection in report.rejections}, "without the format, a .c file is a file it cannot read"


# ------------------------------------------------------------------ options and the command


def test_the_formats_are_layouts_and_collections():
    assert CORPORA == ("stackexchange", "gutenberg", "docs") and set(CORPORA) < set(FORMATS)
    assert set(corpora.BY_NAME) == set(CORPORA)
    reasons = {"other_part", "closed", "other_tags", "unanswered", "no_good_answer", "no_worse_answer", "artificial_post", "malformed_post",
               "empty_post", "incomplete", "too_short", "other_language", "language_unknown", "not_a_text", "not_documentation"}  # fmt: skip
    assert set(corpora.LEFT_OUT) == reasons, "every count the command prints has its meaning"


@pytest.mark.parametrize(
    "format, options, said",
    [
        ("stackexchange", {"score": 5}, "has no option 'score'"),
        ("stackexchange", {"records": "pairs"}, "must be one of conversations, preferences"),
        ("stackexchange", {"min_score": "high"}, "option min_score"),
        ("stackexchange", {"gap": 0}, "must be 1 or more"),
        ("stackexchange", {"part": "test"}, "must be one of all, training, held_out"),
        ("stackexchange", {"held_out_every": 1}, "must be 2 or more"),
        ("gutenberg", {"unwrap": "maybe"}, "must be yes or no"),
        ("docs", {"min_chars": -1}, "must be 0 or more"),
        (None, {"min_chars": 5}, "options belong to a collection's converter"),
    ],
)
def test_an_option_that_cannot_be_read_stops_the_conversion_before_anything_is_written(tmp_path, format, options, said):
    folder = dump(tmp_path / "raw", *POSTS)
    (folder / "1.txt").write_text(book(), encoding="utf-8")
    with pytest.raises(ValueError, match=said):
        convert([Source(folder, "CC-BY-SA-4.0", None, format, options)], tmp_path / "out")
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_the_command_converts_a_dump_and_says_what_it_left_out(tmp_path, capsys):
    folder = dump(tmp_path / "stackoverflow.com", *POSTS, question(20), question(30), answer(31, 30, 0))
    assert run("convert", folder, "--format", "stackexchange", "--license", "CC-BY-SA-4.0",
               "--set", "records=preferences", "--set", "min-score=2", "--out", tmp_path / "data") == 0  # fmt: skip
    printed = capsys.readouterr()
    assert "Converted 1 of 1 files into 1 records." in printed.out
    assert "Left out (2): not used, and nothing is wrong with them." in printed.out
    assert "questions with no answer" in printed.out and "less than min_score" in printed.out
    assert "choosing answers" in printed.err, "a long conversion says how far it is"
    assert run("convert", folder, "--format", "stackexchange", "--license", "CC-BY-SA-4.0", "--json", "--out", tmp_path / "json") == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out)["left_out"] == {"no_good_answer": 1, "unanswered": 1} and printed.err == ""


def test_a_sources_file_gives_each_collection_its_options(tmp_path, capsys):
    dump(tmp_path / "stackoverflow.com", *POSTS)
    library(tmp_path, {"1342.txt": book()})
    repositories(tmp_path)
    (tmp_path / "sources.json").write_text(json.dumps([
        {"path": "gutenberg", "license": "LicenseRef-public-domain", "format": "gutenberg", "options": {"language": ["en"]}},
        {"path": "source_docs", "license": "LicenseRef-mixed", "format": "docs"},
        {"path": "stackoverflow.com", "license": "CC-BY-SA-4.0", "format": "stackexchange", "options": {"min_score": 5, "tags": ["python"]}},
    ]), encoding="utf-8")  # fmt: skip
    assert run("convert", "--sources", tmp_path / "sources.json", "--json", "--out", tmp_path / "data") == 0
    report = json.loads(capsys.readouterr().out)
    assert {shard["license"]: shard["records"] for shard in report["shards"]} == {
        "CC-BY-SA-4.0": 1, "LicenseRef-mixed": 3, "LicenseRef-public-domain": 1}  # fmt: skip


@pytest.mark.parametrize(
    "arguments, said",
    [
        (["--set", "min_score=5"], "add --format stackexchange"),
        (["--format", "stackexchange", "--set", "min_score"], "--set takes NAME=VALUE"),
        (["--format", "stackexchange", "--set", "votes=5"], "has no option 'votes'"),
        (["--format", "gutenberg"], "no .txt files here"),
    ],
)
def test_the_command_says_what_is_wrong_with_an_option(tmp_path, capsys, arguments, said):
    folder = dump(tmp_path / "stackoverflow.com", *POSTS)
    assert run("convert", folder, *arguments, "--out", tmp_path / "data") == 2
    assert said in capsys.readouterr().err and not (tmp_path / "data").exists()
