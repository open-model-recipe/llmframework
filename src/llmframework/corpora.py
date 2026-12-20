"""Converters for particular collections of raw data (``docs/SPEC.md`` §5, I18–I20).

A file's format says how to read it, not what it is for. Three collections need more:

``stackexchange``  A Stack Exchange data dump (``Posts.xml``). Each question with its best
                   answer is a conversation; with a poorly voted answer beside it, a
                   preference.
``gutenberg``      Project Gutenberg texts (``.txt`` files, and ``pg_catalog.csv``). The
                   book alone: the notices before and after it are not the book.
``docs``           Documentation source files in checkouts of Git repositories
                   (Markdown, reStructuredText, DocBook SGML, plain text).

Each is chosen with ``Source(format=...)`` and takes ``options``. What an option leaves
out is counted (``Tally``), not rejected: nothing is wrong with a closed question.

The source is a folder, a file, or an archive of either (I21): the dump or the library
as it was downloaded.
"""

from __future__ import annotations

import csv
import functools
import html
import html.parser
import itertools
import os
import re
import sqlite3
import tempfile
import xml.parsers.expat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from llmframework.ingest import (
    EXTRACTORS, Extractor, Item, Reject, Source, Tally, archive_extractor, archive_holds, archive_kind, normalise, open_member,
)  # fmt: skip
from llmframework.manifest import sha256_file

# Set by a caller that wants to be told how a long conversion is going (the command line
# prints it): called with a short line of text.
progress: Callable[[str], None] | None = None


def _say(text: str) -> None:
    if progress is not None:
        progress(text)


# What each count of items left out means, as the command line prints it.
LEFT_OUT = {
    "closed": "closed questions (closed=yes uses them)",
    "other_tags": "questions without any of the tags asked for",
    "unanswered": "questions with no answer",
    "no_good_answer": "questions whose best answer scores less than min_score",
    "no_worse_answer": "questions with no answer poor enough to be the rejected one (rejected_score, gap)",
    "other_part": "questions that belong to the other part (part=training, part=held_out)",
    "artificial_post": "posts the dump adds that are not on the site",
    "malformed_post": "posts whose id, question or score cannot be read",
    "empty_post": "questions or answers with no text",
    "incomplete": "questions or answers whose other half is not in the file",
    "too_short": "shorter than min_chars",
    "other_language": "books in a language not asked for",
    "language_unknown": "books whose language is not stated (language was asked for)",
    "not_a_text": "catalogue entries that are not texts (sound, pictures, data)",
    "not_documentation": "licence texts and build files (LICENSE, requirements.txt, CMakeLists.txt)",
}

# ------------------------------------------------------------------------------ options


def _whole(low: int) -> Callable[[Any], int]:
    def parse(value: Any) -> int:
        number = int(str(value).strip())
        if number < low:
            raise ValueError(f"must be {low} or more")
        return number

    return parse


def _number(value: Any) -> int:
    return int(str(value).strip())


def _yes_no(value: Any) -> bool:
    text = str(value).strip().lower()
    if text in ("yes", "true", "1", "on"):
        return True
    if text in ("no", "false", "0", "off"):
        return False
    raise ValueError("must be yes or no")


def _names(value: Any) -> tuple[str, ...]:
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    return tuple(sorted({str(item).strip().lower() for item in items if str(item).strip()}))


def _one_of(*allowed: str) -> Callable[[Any], str]:
    def parse(value: Any) -> str:
        text = str(value).strip().lower()
        if text not in allowed:
            raise ValueError(f"must be one of {', '.join(allowed)}")
        return text

    return parse


@dataclass(frozen=True)
class Corpus:
    name: str
    # option → (default, how to read a value given as text or as JSON)
    options: Mapping[str, tuple[Any, Callable[[Any], Any]]]
    # Whether it reads a file, by the file's path below the folder (or in the archive) given.
    reads: Callable[[str], bool]
    extractor: Callable[[Path], Extractor | None]
    nothing: str  # said when ``find`` finds none
    # Options whose value is a file: recorded by its content, not by where it is.
    paths: tuple[str, ...] = ()  # their default is a file name, looked for beside the data
    # True: its extractor reads one large file out of an archive itself, as a stream.
    streams: bool = False

    def find(self, path: Path) -> list[Path]:
        """The files to read: the one given; or, of a folder, the ones this collection
        reads, and failing those the archives in it that hold any."""
        if path.is_file():
            return [path] if archive_kind(path) is None or archive_holds(path, self.reads) else []
        inside = sorted(file for file in path.rglob("*") if file.is_file())
        found = [file for file in inside if self.reads(file.relative_to(path).as_posix())]
        return found or [file for file in inside if archive_kind(file) and archive_holds(file, self.reads)]

    def reader(self, path: Path) -> Extractor | None:
        """The extractor for one of the files ``find`` gave."""
        if archive_kind(path) is None or self.streams:
            return self.extractor(path)
        return archive_extractor(self.name, lambda member: self.extractor(Path(member)) if self.reads(member) else False)

    def settle(self, given: Mapping[str, Any], base: Path) -> dict[str, Any]:
        """Every option with its value: the one given, or the default. Raises
        ``ValueError`` for an option the collection does not have or cannot read."""
        unknown = sorted(set(given) - set(self.options))
        if unknown:
            raise ValueError(f"format {self.name} has no option {unknown[0]!r} (it has: {', '.join(sorted(self.options))})")
        settled: dict[str, Any] = {}
        for key, (default, parse) in self.options.items():
            if key in self.paths:  # a file: the one named, or the one of that name beside the data
                named = Path(str(given[key])) if key in given else (base if base.is_dir() else base.parent) / default
                if key in given and not named.is_file():
                    raise ValueError(f"format {self.name}, option {key}: no such file: {named}")
                settled[key] = os.path.abspath(named) if named.is_file() else None
            elif key not in given:
                settled[key] = default
            else:
                try:
                    settled[key] = parse(given[key])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"format {self.name}, option {key}: {error}") from None
        return settled

    def recorded(self, options: Mapping[str, Any]) -> dict[str, Any]:
        """The options as the manifest keeps them (I2): what they were, never where a file was."""
        kept = {}
        for key, value in options.items():
            if key in self.paths:
                value = None if value is None else _file_sha256(value)
            kept[key] = list(value) if isinstance(value, tuple) else value
        return kept


@functools.lru_cache(maxsize=None)
def _file_sha256(path: str) -> str:
    return sha256_file(Path(path))


# ----------------------------------------------------------------- HTML → readable text

_DROPPED = frozenset("script style noscript template svg head iframe button select textarea canvas object".split())
_BREAKS = frozenset(
    "address article aside blockquote details dd div dl dt fieldset figcaption figure footer form header hr "
    "main nav p section summary table tbody thead tfoot ul ol".split()
)
_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())
_LANGUAGE = re.compile(r"(?:^|\s)lang(?:uage)?-([\w+#.-]+)")
_TOKEN = "\x00"


class _Markdown(html.parser.HTMLParser):
    """HTML as the text a person would have typed: paragraphs apart, headings and list
    items marked, and code exactly as it was, fenced."""

    def __init__(self, skip_classes: tuple[str, ...] = ()) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.blocks: list[str] = []  # code blocks, put back after the text is tidied
        self.skip_classes = set(skip_classes)
        self.skipping: tuple[str, int] | None = None  # (tag, depth) of the element being left out
        self.pre: list[str] | None = None
        self.language = ""
        self.lists: list[list[Any]] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        attributes = dict(attrs)
        if self.skipping is not None:
            if tag == self.skipping[0] and tag not in _VOID:
                self.skipping = (tag, self.skipping[1] + 1)
            return
        classes = set((attributes.get("class") or "").split())
        if tag in _DROPPED or classes & self.skip_classes:
            if tag not in _VOID:
                self.skipping = (tag, 1)
            return
        if self.pre is not None:
            if tag == "br":
                self.pre.append("\n")
            self._language(attributes)
            return
        if tag == "pre":
            self.pre, self.language = [], ""
            self._language(attributes)
        elif tag == "br":
            self.out.append("\n")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("ul", "ol"):
            self.lists.append([tag, 0])
            self.out.append("\n\n" if len(self.lists) == 1 else "")
        elif tag == "li":
            marker = "- "
            if self.lists and self.lists[-1][0] == "ol":
                self.lists[-1][1] += 1
                marker = f"{self.lists[-1][1]}. "
            self.out.append("\n" + "  " * max(len(self.lists) - 1, 0) + marker)
        elif tag == "tr":
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append("| ")
        elif tag == "code":
            self.out.append("`")
        elif tag in _BREAKS:
            self.out.append("\n\n")

    def handle_startendtag(self, tag: str, attrs: Any) -> None:
        if tag == "br" and self.skipping is None:
            (self.pre if self.pre is not None else self.out).append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.skipping is not None:
            if tag == self.skipping[0]:
                self.skipping = None if self.skipping[1] == 1 else (tag, self.skipping[1] - 1)
            return
        if tag == "pre" and self.pre is not None:
            code = "".join(self.pre).strip("\n")
            fence = "````" if "```" in code else "```"
            self.blocks.append(f"{fence}{self.language}\n{code}\n{fence}")
            self.out.append(f"\n\n{_TOKEN}{len(self.blocks) - 1}{_TOKEN}\n\n")
            self.pre = None
        elif self.pre is not None:
            return
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n")
        elif tag in ("ul", "ol"):
            if self.lists:
                self.lists.pop()
            self.out.append("\n\n" if not self.lists else "\n")
        elif tag in ("td", "th"):
            self.out.append(" ")
        elif tag == "tr":
            self.out.append("|")
        elif tag == "code":
            self.out.append("`")
        elif tag in _BREAKS:
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self.skipping is not None:
            return
        if self.pre is not None:
            self.pre.append(data)
        else:
            self.out.append(re.sub(r"\s+", " ", data.replace(_TOKEN, "")))

    def _language(self, attributes: Mapping[str, str | None]) -> None:
        if self.language:
            return
        named = attributes.get("data-language") or ""
        found = _LANGUAGE.search(attributes.get("class") or "")
        self.language = named.strip() or (found.group(1) if found else "")

    def text(self) -> str:
        lines = []
        for line in "".join(self.out).split("\n"):
            bare = line.strip()
            listed = re.match(r"(?:- |\d+\. )", bare)
            indent = len(line) - len(line.lstrip(" ")) if listed else 0
            lines.append(" " * (indent - indent % 2) + re.sub(r"[ \t]+", " ", bare))
        tidy = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        return re.sub(f"{_TOKEN}(\\d+){_TOKEN}", lambda token: self.blocks[int(token.group(1))], tidy)


def html_to_markdown(markup: str, skip_classes: tuple[str, ...] = ()) -> str:
    """The text of an HTML fragment, laid out as Markdown.

    Code in ``<pre>`` keeps every space and line and is fenced, with its language when
    the markup names one; ``<code>`` in a sentence is in backticks; headings, list items
    and table rows are marked; everything else is paragraphs. Links keep their words and
    lose their addresses, and pictures are left out. Elements with a class in
    ``skip_classes`` are left out whole.
    """
    parser = _Markdown(skip_classes)
    parser.feed(markup)
    parser.close()
    if parser.pre is not None:  # an unclosed <pre>: what it held is still code
        parser.handle_endtag("pre")
    return parser.text()


# ------------------------------------------------------------------- Stack Exchange dump

_TAG = re.compile(r"[^<>|]+")  # tags are written <a><b> in older dumps and |a|b| in newer ones
# Two posts that dumps from July 2025 onward add and that are not on the site.
ARTIFICIAL = frozenset({"1000000001", "1000000010"})
BATCH = 50_000
REPORT_EVERY = 2_000_000


def _rows(path: Path) -> Iterator[dict[str, str]]:
    """The attributes of every ``<row>`` of a dump file, reading a little at a time: the
    file may be far larger than memory."""
    found: list[dict[str, str]] = []

    def refuse(*_: Any) -> None:
        raise Reject("unsafe_xml")  # I12

    def start(name: str, attributes: dict[str, str]) -> None:
        if name == "row":
            found.append(attributes)

    parser = xml.parsers.expat.ParserCreate()
    parser.EntityDeclHandler = refuse
    parser.StartElementHandler = start
    # In an archive the file is read as it is unpacked, and never written to disk.
    with (open(path, "rb") if archive_kind(path) is None else open_member(path, _is_posts)) as file:
        while True:
            chunk = file.read(1 << 20)
            try:
                parser.Parse(chunk, not chunk)
            except xml.parsers.expat.ExpatError:
                raise Reject("malformed_xml") from None
            yield from found
            found.clear()
            if not chunk:
                return


def _stackexchange(path: Path, source: Source) -> Iterator[Item]:
    """Questions with their answers, from ``Posts.xml`` (I18).

    The file is read twice and never held in memory: the first reading notes every
    answer's question and score, from which each question's answers are chosen (the
    accepted one if it scores ``min_score`` or more, else the best scored); the second takes the text of the posts chosen, and writes a record when a question and
    its answers have all been seen. What waits in between is kept in a file on disk.
    """
    options = source.options or {}
    pairs = options["records"] == "preferences"
    tags, part, tally = set(options["tags"]), options["part"], Counter()
    with tempfile.TemporaryDirectory(prefix="llmframework-") as work:
        db = sqlite3.connect(os.path.join(work, "posts.sqlite"))
        try:
            db.executescript(
                "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;"
                "CREATE TABLE questions(id INTEGER PRIMARY KEY, accepted INTEGER);"
                "CREATE TABLE answers(id INTEGER PRIMARY KEY, parent INTEGER, score INTEGER);"
                "CREATE TABLE picks(question INTEGER PRIMARY KEY, chosen INTEGER, rejected INTEGER);"
                "CREATE TABLE needed(answer INTEGER PRIMARY KEY, question INTEGER);"
                "CREATE TABLE held(id INTEGER PRIMARY KEY, text TEXT);"
            )
            questions: list[tuple[int, int]] = []
            answers: list[tuple[int, int, int]] = []

            def flush() -> None:
                db.executemany("INSERT OR REPLACE INTO questions VALUES (?, ?)", questions)
                db.executemany("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)", answers)
                questions.clear()
                answers.clear()

            for count, row in enumerate(_rows(path), start=1):
                if count % REPORT_EVERY == 0:
                    _say(f"{path.name}: first reading, {count:,} posts")
                try:
                    kind = row.get("PostTypeId")
                    if row.get("Id") in ARTIFICIAL:
                        tally["artificial_post"] += 1
                    elif kind == "1":
                        if "ClosedDate" in row and not options["closed"]:
                            tally["closed"] += 1
                        elif tags and not tags & {tag.lower() for tag in _TAG.findall(row.get("Tags", ""))}:
                            tally["other_tags"] += 1
                        elif part != "all" and (int(row["Id"]) % options["held_out_every"] == 0) != (part == "held_out"):
                            tally["other_part"] += 1
                        else:
                            questions.append((int(row["Id"]), int(row.get("AcceptedAnswerId") or 0)))
                    elif kind == "2":
                        answers.append((int(row["Id"]), int(row["ParentId"]), int(row.get("Score") or 0)))
                except (KeyError, ValueError):
                    tally["malformed_post"] += 1
                if len(questions) + len(answers) >= BATCH:
                    flush()
            flush()

            _say(f"{path.name}: choosing answers")
            db.execute("CREATE INDEX by_parent ON answers(parent, score DESC, id)")
            asked = db.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
            ranked = db.execute(
                "SELECT a.parent, a.id, a.score, q.accepted FROM answers a JOIN questions q ON q.id = a.parent "
                "ORDER BY a.parent, a.score DESC, a.id"
            )
            chosen: list[tuple[int, int, int | None]] = []
            answered = 0
            writer = db.cursor()

            def keep() -> None:
                writer.executemany("INSERT INTO picks VALUES (?, ?, ?)", chosen)
                writer.executemany("INSERT OR REPLACE INTO needed VALUES (?, ?)",
                                   [(answer, question) for question, *both in chosen for answer in both if answer])  # fmt: skip
                chosen.clear()

            for question, group in itertools.groupby(ranked, key=lambda found: found[0]):
                answered += 1
                offered = list(group)  # the best first
                accepted = offered[0][3]
                good = [answer for answer in offered if answer[2] >= options["min_score"]]
                best = next((answer for answer in good if answer[1] == accepted), good[0] if good else None)
                if best is None:
                    tally["no_good_answer"] += 1
                    continue
                worst = None
                if pairs:
                    worse = [answer for answer in offered if answer[1] != best[1]
                             and answer[2] <= options["rejected_score"] and answer[2] <= best[2] - options["gap"]]  # fmt: skip
                    if not worse:
                        tally["no_worse_answer"] += 1
                        continue
                    worst = min(worse, key=lambda answer: (answer[2], answer[1]))[1]
                chosen.append((question, best[1], worst))
                if len(chosen) >= BATCH:
                    keep()
            keep()
            if asked > answered:
                tally["unanswered"] += asked - answered
            picked = db.execute("SELECT COUNT(*) FROM picks").fetchone()[0]

            written = 0
            for count, row in enumerate(_rows(path), start=1):
                if count % REPORT_EVERY == 0:
                    _say(f"{path.name}: second reading, {count:,} posts, {written:,} records")
                kind = row.get("PostTypeId")
                if kind not in ("1", "2") or not (row.get("Id") or "").isdigit() or row["Id"] in ARTIFICIAL:
                    continue
                post = int(row["Id"])
                if kind == "1":
                    question = post
                else:
                    owner = db.execute("SELECT question FROM needed WHERE answer = ?", (post,)).fetchone()
                    if owner is None:
                        continue
                    question = owner[0]
                pick = db.execute("SELECT chosen, rejected FROM picks WHERE question = ?", (question,)).fetchone()
                if pick is None:
                    continue
                body = html_to_markdown(row.get("Body", ""))
                if kind == "1" and row.get("Title", "").strip():
                    body = f"{row['Title'].strip()}\n\n{body}"
                db.execute("INSERT OR REPLACE INTO held VALUES (?, ?)", (post, normalise(body)))
                wanted = [question, pick[0]] + ([pick[1]] if pairs else [])
                texts = dict(db.execute(f"SELECT id, text FROM held WHERE id IN ({', '.join('?' * len(wanted))})", wanted))
                if len(texts) < len(wanted):
                    continue
                db.execute(f"DELETE FROM held WHERE id IN ({', '.join('?' * len(wanted))})", wanted)
                written += 1
                if not all(texts.values()):
                    tally["empty_post"] += 1
                    continue
                payload: dict[str, Any] = {"messages": [{"role": "user", "content": texts[question]}]}
                where = f"question {question}, answer {pick[0]}"
                if pairs:
                    payload.update(chosen=texts[pick[0]], rejected=texts[pick[1]])
                    where += f", rejected answer {pick[1]}"
                else:
                    payload["messages"].append({"role": "assistant", "content": texts[pick[0]]})
                yield where, payload, None
            if picked > written:
                tally["incomplete"] += picked - written  # an answer whose question is not in the file, or the reverse
        finally:
            db.close()
    for reason, count in sorted(tally.items()):
        yield None, None, Tally(reason, count)


def _is_posts(name: str) -> bool:
    return name.rsplit("/", 1)[-1].lower() == "posts.xml"


STACKEXCHANGE = Corpus(
    name="stackexchange",
    options={
        "records": ("conversations", _one_of("conversations", "preferences")),
        "min_score": (1, _number),  # the least score of the answer that is used
        "tags": ((), _names),  # only questions with one of these tags; none: every question
        "closed": (False, _yes_no),  # whether closed questions are used
        "rejected_score": (0, _number),  # preferences: the most score the worse answer may have
        "gap": (3, _whole(1)),  # preferences: how far below the better answer it must be
        # The questions are in two parts that share none: one in every held_out_every (by its
        # number) is held out, to judge a model on; the rest are for training.
        "part": ("all", _one_of("all", "training", "held_out")),
        "held_out_every": (100, _whole(2)),
    },
    reads=_is_posts,
    extractor=lambda path: Extractor("stackexchange", lambda: "1", _stackexchange, itemised=True),
    nothing="no Posts.xml here: give a Stack Exchange data dump (the archive as downloaded, or the folder it was unpacked into), or its Posts.xml",
    streams=True,
)


# --------------------------------------------------------------------- Project Gutenberg

_PG_START = re.compile(r"\*{3}\s*START OF (?:THE |THIS )?PROJECT GUTENBERG EBOOK.{0,300}?\*{3}", re.I | re.S)
_PG_END = re.compile(r"\*{3}\s*END OF (?:THE |THIS )?PROJECT GUTENBERG EBOOK", re.I)
_PG_COPYRIGHTED = re.compile(r"copyrighted\W{0,3}project\W+gutenberg", re.I)
_PG_NAMED = re.compile(r"project\s+gutenberg|distributed\s+proofread|pgdp\.net|gutenberg\.org", re.I)
_PG_CREDIT = re.compile(r"(?:produced|prepared|transcribed|scanned|digitized) by|e-?text prepared|^credits?:", re.I)
_PG_FIELD = re.compile(r"^(Title|Language):[ \t]*(.+)$", re.M)
_PG_NUMBER = re.compile(r"(\d+)")
# The names Project Gutenberg's own header gives a language, for a book the catalogue does not list.
_PG_LANGUAGES = {
    "english": "en", "french": "fr", "german": "de", "spanish": "es", "italian": "it", "portuguese": "pt",
    "dutch": "nl", "finnish": "fi", "latin": "la", "chinese": "zh", "japanese": "ja", "swedish": "sv",
    "danish": "da", "greek": "el", "polish": "pl", "russian": "ru", "hungarian": "hu", "norwegian": "no",
    "esperanto": "eo", "catalan": "ca", "czech": "cs", "tagalog": "tl", "welsh": "cy",
}  # fmt: skip
EDGE = 5  # paragraphs at each end of a book looked at for credits and notices


@functools.lru_cache(maxsize=4)
def _catalogue(path: str) -> dict[str, dict[str, str]]:
    """``pg_catalog.csv`` by book number. Its columns: Text#, Type, Issued, Title, Language,
    Authors, Subjects, LoCC, Bookshelves."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as file:
        return {row["Text#"].strip(): row for row in csv.DictReader(file) if (row.get("Text#") or "").strip()}


def unwrap(text: str) -> str:
    """Paragraphs as running text. A book typed to a line length has a line break every
    seventy characters that its author never wrote; a paragraph whose lines all reach
    most of that length, and none of which is indented, is joined. Verse, tables and
    anything indented are left exactly as they are."""
    blocks = []
    for block in text.split("\n\n"):
        lines = block.split("\n")
        wrapped = len(lines) > 1 and all(len(line) >= 45 for line in lines[:-1]) and not any(line[:1].isspace() for line in lines)
        blocks.append(" ".join(line.strip() for line in lines) if wrapped else block)
    return "\n\n".join(blocks)


def gutenberg_book(raw: str) -> tuple[str, str]:
    """(what comes before the book, the book) of a Project Gutenberg text file.

    The book is what lies between the START and END lines, without the paragraphs at
    either end that credit the transcribers or name Project Gutenberg: its licence asks
    that every reference to it be removed from a text that is used apart from it.
    Raises ``Reject("no_gutenberg_markers")`` when the file has no START line.
    """
    start = _PG_START.search(raw)
    if start is None:
        raise Reject("no_gutenberg_markers")
    body = raw[start.end():]
    end = _PG_END.search(body)
    paragraphs = normalise(body[: end.start()] if end else body).split("\n\n")
    kept = [
        paragraph for index, paragraph in enumerate(paragraphs)
        if not ((index < EDGE or index >= len(paragraphs) - EDGE)
                and (_PG_NAMED.search(paragraph) or (len(paragraph) < 400 and _PG_CREDIT.search(paragraph))))
    ]  # fmt: skip
    return raw[: start.start()], "\n\n".join(kept)


def _gutenberg(path: Path, source: Source) -> Iterator[Item]:
    options = source.options or {}
    data = path.read_bytes()
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw = data.decode("cp1252", errors="replace")  # the older files
    header, book = gutenberg_book(raw)
    if _PG_COPYRIGHTED.search(header):
        raise Reject("copyrighted")
    number = _PG_NUMBER.search(path.stem)
    listed = _catalogue(options["catalog"]).get(number.group(1)) if number and options["catalog"] else None
    stated = dict(_PG_FIELD.findall(header))
    if listed is not None and (listed.get("Type") or "Text").strip() != "Text":
        yield None, None, Tally("not_a_text")
        return
    if options["language"]:
        if listed is not None:
            languages = {code.strip().lower() for code in (listed.get("Language") or "").split(";") if code.strip()}
        else:
            name = stated.get("Language", "").strip().lower()
            languages = {_PG_LANGUAGES[name]} if name in _PG_LANGUAGES else set()
        if not languages:
            yield None, None, Tally("language_unknown")
            return
        if not languages <= set(options["language"]):
            yield None, None, Tally("other_language")
            return
    if options["unwrap"]:
        book = unwrap(book)
    if len(book) < options["min_chars"]:
        yield None, None, Tally("too_short")
        return
    title = " ".join(((listed or {}).get("Title") or stated.get("Title") or "").split())
    yield f"pg:{number.group(1) if number else path.stem}" + (f" {title}" if title else ""), {"text": book}, None


GUTENBERG = Corpus(
    name="gutenberg",
    options={
        "catalog": ("pg_catalog.csv", str),  # the catalogue file; by default the one in the folder given, if any
        "language": ((), _names),  # only books wholly in these languages, by code (en, fr); none: every book
        "min_chars": (500, _whole(0)),  # shorter books are left out
        "unwrap": (True, _yes_no),  # join the lines of each paragraph
    },
    reads=lambda name: name.lower().endswith(".txt"),
    extractor=lambda path: Extractor("gutenberg", lambda: "1", _gutenberg, itemised=True),
    nothing="no .txt files here: give the Project Gutenberg texts (txt-files.tar as downloaded, or the folder it was unpacked into)",
    paths=("catalog",),
)


# -------------------------------------------------- documentation sources from Git checkouts

DOC_SUFFIXES = frozenset({".md", ".markdown", ".rst", ".sgml", ".txt"})
# Text files a repository keeps that are not its documentation: build inputs and legal texts.
_NOT_DOCS = re.compile(r"(?:cmakelists|requirements.*|constraints.*|licen[sc]e.*|copying.*|notice.*|robots|manifest|"
                       r"top_level|sources|dependency_links|entry_points)\.txt|licen[sc]e(?:\..*)?|copying(?:\..*)?", re.I)  # fmt: skip


def _is_doc(name: str) -> bool:
    *folders, file = name.split("/")
    return Path(file).suffix.lower() in DOC_SUFFIXES and not any(folder.startswith(".") for folder in folders)


def _docs_extractor(path: Path) -> Extractor | None:
    """The reader the file's own format has, which then leaves out what is too short to
    be documentation: licence stubs, empty indexes, one-line redirects."""
    reader = EXTRACTORS.get(path.suffix.lower())
    if reader is None:
        return None

    def extract(file: Path, source: Source) -> Iterator[Item]:
        if _NOT_DOCS.fullmatch(file.name):
            yield None, None, Tally("not_documentation")
            return
        least = max((source.options or {})["min_chars"], 1)
        for locator, payload, reason in reader.extract(file, source):
            if payload is not None and "text" in payload and len(normalise(payload["text"])) < least:
                yield None, None, Tally("too_short")
            else:
                yield locator, payload, reason

    return Extractor(reader.name, reader.version, extract)


DOCS = Corpus(
    name="docs",
    options={"min_chars": (100, _whole(0))},  # shorter files are left out
    reads=_is_doc,
    extractor=_docs_extractor,
    nothing="no documentation files here (.md, .rst, .sgml, .txt): give the folder the repositories were cloned into, or an archive of one",
)

BY_NAME: Mapping[str, Corpus] = {corpus.name: corpus for corpus in (STACKEXCHANGE, GUTENBERG, DOCS)}
