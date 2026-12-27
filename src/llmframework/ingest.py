"""Raw files (PDF, DOCX, HTML, XML, JSON, JSONL, CSV, XLSX, XLS, text, Markdown) → canonical
shards + manifest.

Spec: ``docs/SPEC.md`` §5 (invariants I1–I8).

Canonical record, one JSON object per line, keys sorted::

    {"id": "<sha256>", "text": "...",
     "source": {"path": "...", "sha256": "...", "license": "...",
                "extractor": "html", "extractor_version": "1"}}

``id`` is the SHA-256 of the source file's hash, the record's position in that file and
its content, so it is unique per record and stable across runs.

A record holds one of four kinds of content (``record_kind``)::

    text          {"text": "..."}
    conversation  {"messages": [{"role": "user", "content": "..."}, ...]}
    preference    {"messages": [... ending with the user], "chosen": "...", "rejected": "..."}
    feedback      {"messages": [... ending with the assistant], "label": true}

A preference record is a prompt with a better and a worse reply (DPO, reward modelling); a
feedback record is a conversation whose last reply is marked as wanted or unwanted (KTO).
JSON and JSONL in the layouts other tools use are read by naming the layout,
``Source(format="alpaca" | "sharegpt" | "openai")`` (I13).

Extractors are plug-ins: ``EXTRACTORS`` maps a file suffix to an ``Extractor``. Three formats
need an optional library (``pip install llmframework[formats]``): PDF (``pypdf``), XLSX
(``openpyxl``) and XLS (``xlrd``). Without it the file is rejected as
``extractor_unavailable``. Everything else uses the standard library.

Tabular and record formats (JSON, JSONL, CSV, TSV, XLSX, XLS) never guess which field is
the content: they need a ``text`` field or column, or a mapping that names one (I5, I9).
Legacy binary ``.doc`` is not read: it is rejected as ``needs_conversion`` (I10).

Some collections need more than their files' format says: a question-and-answer site's
export is conversations, a library of books has a licence notice in every file. A source
with ``format="stackexchange" | "gutenberg" | "docs"`` is read by a converter made for it
(``llmframework.corpora``, I18–I20), with its ``options``.

A training stage cuts a record to its context length, so a book kept as one record would
lose everything after its first page. A text record longer than ``max_chars`` is therefore
split into several, at paragraph and sentence ends (I15); each carries its place in
``source`` as ``part`` and ``parts``. PDF text is cleaned of what the page layout added:
running headers, footers and page numbers, and words hyphenated at a line end (I16). A
file that was read but looks badly extracted is named in the report's ``notices`` (I17).
"""

from __future__ import annotations

import contextlib
import csv
import html
import html.parser
import io
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unicodedata
import zipfile
import zlib
import xml.etree.ElementTree as ElementTree
import xml.parsers.expat
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from llmframework.errors import ManifestError
from llmframework.licenses import UNKNOWN_LICENSE, canonical_license
from llmframework.manifest import (
    Manifest,
    build_manifest,
    canonical_json,
    save_manifest,
    sha256_bytes,
    sha256_file,
)

MAX_SHARD_BYTES = 256 * 1024**2
# The longest text record, in characters, before it is split (I15). About 750 tokens of
# English prose, more for dense technical text: within a context of 1024 tokens.
DEFAULT_MAX_CHARS = 3000
SPLITTER_VERSION = "1"


@dataclass(frozen=True)
class Source:
    path: Path  # a file, or a directory (every file under it, with the same licence and mapping)
    license: str | None = None  # None → the shard is quarantined as ``unknown_license`` (I6)
    # Canonical field → field in the file. JSON, JSONL, CSV, XLSX, XLS: ``{"text": "body"}``.
    # XML: ``{"record": "entry", "text": "body"}`` (element names; both optional).
    # With a ``format``, it renames that format's fields: ``{"instruction": "question"}``.
    mapping: Mapping[str, str] | None = None
    # The layout of JSON and JSONL records, and of table rows for "alpaca". None: the
    # canonical fields. "alpaca": instruction, input, output, system, history. "sharegpt":
    # conversations of {from, value}. "openai": messages of {role, content}. Each may also
    # carry chosen and rejected (a preference) or label (feedback).
    # Or a collection with a converter of its own (``CORPORA``): "stackexchange" (a Stack
    # Exchange data dump), "gutenberg" (Project Gutenberg texts), "docs" (documentation
    # source files from Git repositories).
    format: str | None = None
    # Settings of a collection's converter, e.g. ``{"records": "preferences"}``.
    options: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Rejection:
    source: str  # path of the input file
    locator: str | None  # e.g. "line 2"; None when the whole file was rejected
    # "malformed_json" | "not_an_object" | "missing_mapping" | "missing_field" | "needs_ocr" |
    # "unsupported_format" | "empty" | "undecodable" | "unreadable" | "malformed_pdf" |
    # "malformed_docx" | "malformed_xml" | "malformed_csv" | "malformed_spreadsheet" | "unsafe_xml" |
    # "too_large" | "encrypted" | "extractor_unavailable" | "needs_conversion" |
    # "unsupported_role" | "ambiguous_record" | "malformed_archive" | "nothing_to_read"
    reason: str


@dataclass(frozen=True)
class Notice:
    """A file that was converted but may not have been read well (I17). Nothing is held
    back because of one: it says which files to look at."""

    source: str  # path of the input file
    # "pages_without_text" | "little_text" | "garbled_text" | "spaced_letters"
    reason: str
    detail: str


@dataclass(frozen=True)
class Tally:
    """Items a collection's converter left out because of its options: a closed question,
    a book in another language. Not rejections: nothing was wrong with them."""

    reason: str
    count: int = 1


@dataclass(frozen=True)
class IngestReport:
    manifest: Manifest
    discovered: int  # input files seen
    converted: int  # input files that produced at least one record
    records: int
    rejections: tuple[Rejection, ...]
    notices: tuple[Notice, ...] = ()
    split: int = 0  # text records that were longer than max_chars and became several
    longest: int = 0  # characters in the longest text record written
    left_out: Mapping[str, int] = dataclasses.field(default_factory=dict)  # reason → items left out by options
    passed_over: int = 0  # input files that gave no record because of options, and are not rejections


class Reject(Exception):
    """Raised by an extractor to reject a whole file; the argument is the reason code."""


# An extractor yields (locator, payload, reason): a payload (the content of a record, in
# one of the four kinds above) for a record, or a reason code for an item it rejects. A
# ``Notice`` in place of the reason is a remark about the file, not a rejection, and a
# ``Tally`` counts items left out by the source's options.
Item = tuple[str | None, Mapping[str, Any] | None, "str | Notice | Tally | None"]


@dataclass(frozen=True)
class Extractor:
    name: str
    version: Callable[[], str]  # called lazily: it may need to import an optional library
    extract: Callable[[Path, Source], Iterator[Item]]
    # True: each record's locator is kept in its source as ``item``, so that a record made
    # from part of a file (one question of a million) can be traced and attributed.
    itemised: bool = False


# ------------------------------------------------------------------------ normalisation

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING = re.compile(r"[ \t]+\n")
_BLANK_RUN = re.compile(r"\n{3,}")


def normalise(text: str) -> str:
    """NFC, ``\\n`` line endings, no control characters, no trailing or surplus blank space."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _TRAILING.sub("\n", text + "\n")
    return _BLANK_RUN.sub("\n\n", text).strip()


# ----------------------------------------------------------------------------- splitting

_HEADING = re.compile(r"#{1,6} \S")
# Where an over-long stretch of text may be divided, best first: a blank line; a line that
# ends with a sentence (the end of a paragraph, in text that has one paragraph to a line);
# the end of any sentence; the end of a line; a space. The group is the separator, which
# is dropped at a division and kept everywhere else, so no text is lost or altered.
_CLOSE = r"[\"'\u201d\u2019)\]]*"
_WIDE = r"[\u3002\uff01\uff1f][\u300d\u300f\u201d\u2019\uff09]*"
_DIVISIONS = (
    re.compile(r"(\n{2,})"),
    re.compile(rf"[.!?\u2026]{_CLOSE}(\n)|{_WIDE}(\n)"),
    re.compile(rf"[.!?]{_CLOSE}(\s+)|{_WIDE}(\s*)"),
    re.compile(r"(\n)"),
    re.compile(r"([ \t]+)"),
)


def _atoms(text: str, max_chars: int, level: int = 0, lead: str = "") -> Iterator[tuple[str, str]]:
    """``text`` as (separator before, unit) pairs with no unit longer than ``max_chars``,
    each unit as large as the divisions allow."""
    if len(text) <= max_chars:
        yield lead, text
        return
    if level == len(_DIVISIONS):  # no space in max_chars characters: there is nowhere good to cut
        for start in range(0, len(text), max_chars):
            yield (lead if start == 0 else ""), text[start : start + max_chars]
        return
    cut = 0
    for match in _DIVISIONS[level].finditer(text):
        start, end = match.span(match.lastindex)
        if start <= cut or end >= len(text):
            continue
        yield from _atoms(text[cut:start], max_chars, level + 1, lead)
        lead, cut = text[start:end], end
    yield from _atoms(text[cut:], max_chars, level + 1, lead)


def _packed(atoms: Sequence[tuple[str, str]], max_chars: int, aim: float) -> list[str]:
    """``atoms`` joined into pieces of at most ``max_chars``, each as near to ``aim`` as its units allow."""
    pieces: list[str] = []
    held: list[tuple[str, str]] = []
    size = seen = 0  # characters in the piece being filled, and in the text up to here

    def close() -> None:
        nonlocal held, size
        carried = []
        if len(held) > 1 and _HEADING.match(held[-1][1]):
            carried = [held.pop()]
        pieces.append(held[0][1] + "".join(lead + unit for lead, unit in held[1:]))
        held, size = carried, sum(len(unit) for _, unit in carried)

    for lead, unit in atoms:
        more = len(lead) + len(unit)
        # A piece ends where the text is nearest to an even share of it, so that what is
        # left over does not gather into a last piece of a few words.
        if held and (size + more > max_chars or seen + more / 2 >= aim * (len(pieces) + 1)):
            close()
            if held and size + more > max_chars:  # a heading carried over that will not fit with what follows
                close()
        size += len(unit) + (len(lead) if held else 0)
        seen += more
        held.append((lead, unit))
    close()
    if held:
        close()
    return pieces


def split_text(text: str, max_chars: int) -> list[str]:
    """``text`` as pieces of at most ``max_chars`` characters, in order (I15).

    A piece ends at a blank line where it can, then at the end of a paragraph, of a
    sentence, of a line, at a space, and only when a stretch has none of these in the
    middle of a word. The
    pieces are of similar size, so a document is not left with a few words as its last
    piece, and a Markdown heading stays with the text under it. ``max_chars`` of 0 or less
    never splits. Deterministic: the same text and limit give the same pieces.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    atoms = list(_atoms(text, max_chars))
    count = math.ceil(len(text) / max_chars)
    for _ in range(4):  # more pieces than the sizes alone suggest: share the text between that many
        pieces = _packed(atoms, max_chars, len(text) / count)
        if len(pieces) <= count:
            break
        count = len(pieces)
    return [piece for piece in (piece.strip() for piece in pieces) if piece]


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise Reject("undecodable") from None


# --------------------------------------------------------------------------- extractors


def _text(path: Path, source: Source) -> Iterator[Item]:
    yield None, {"text": _decode(path.read_bytes())}, None


_SKIPPED = frozenset(
    "script style noscript template head nav footer aside form svg iframe button select textarea canvas object".split()
)
_BLOCKS = frozenset(
    "address article blockquote br dd div dl dt figcaption figure h1 h2 h3 h4 h5 h6 header hr li main ol p pre "
    "section table td th tr ul".split()
)
_META_CHARSET = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_SPACES = re.compile(r"[ \t\f\v\u00a0]+")


class _VisibleText(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in _SKIPPED:
            self.skipping += 1
        elif tag in _BLOCKS and not self.skipping:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: Any) -> None:  # <br/>: never opens a skipped region
        if tag in _BLOCKS and not self.skipping:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED:
            self.skipping = max(0, self.skipping - 1)
        elif tag in _BLOCKS and not self.skipping:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.parts.append(data)


def _html(path: Path, source: Source) -> Iterator[Item]:
    data = path.read_bytes()
    try:
        markup = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        declared = _META_CHARSET.search(data[:4096])
        try:
            markup = data.decode(declared.group(1).decode("ascii")) if declared else None
        except (LookupError, UnicodeDecodeError):
            markup = None
        if markup is None:
            raise Reject("undecodable") from None
    parser = _VisibleText()
    parser.feed(markup)
    parser.close()
    lines = (_SPACES.sub(" ", line).strip() for line in "".join(parser.parts).split("\n"))
    yield None, {"text": "\n".join(line for line in lines if line)}, None


LAYOUTS = ("alpaca", "sharegpt", "openai")  # how the records of a JSON file or a table are laid out
CORPORA = ("stackexchange", "gutenberg", "docs")  # collections with a converter of their own
FORMATS = LAYOUTS + CORPORA
# The fields each layout reads, by the names ``Source.mapping`` uses for them.
_FORMAT_FIELDS: Mapping[str | None, tuple[str, ...]] = {
    None: ("text", "messages", "chosen", "rejected", "label"),
    "openai": ("messages", "chosen", "rejected", "label"),
    "alpaca": ("instruction", "input", "output", "system", "history", "chosen", "rejected", "label"),
    "sharegpt": ("conversations", "system", "chosen", "rejected", "label"),
}
_SHAREGPT_ROLES = {"human": "user", "gpt": "assistant", "system": "system"}
_ABSENT: Any = object()
Payload = tuple[Mapping[str, Any] | None, str | None]


def _map_object(item: Any, source: Source) -> Payload:
    """Turn one JSON object into a payload, or say why not. The content field is never
    guessed (I5): it is a canonical field, a field the mapping names, or a field of the
    layout the source declares (I13)."""
    if not isinstance(item, Mapping):
        return None, "not_an_object"
    mapping, layout = source.mapping, source.format
    if layout is None:  # a mapping replaces the canonical names: only what it names is read
        fields = dict(mapping) if mapping else {name: name for name in _FORMAT_FIELDS[None]}
    else:  # a mapping renames fields of the layout
        fields = {**{name: name for name in _FORMAT_FIELDS[layout]}, **dict(mapping or {})}

    def get(name: str) -> Any:
        field = fields.get(name)
        value = item.get(field, _ABSENT) if field is not None else _ABSENT
        return _ABSENT if value is None else value  # a null is a field that is not there

    if layout == "alpaca":
        return _alpaca(get)
    if layout == "sharegpt":
        return _sharegpt(get)
    for canonical in ("text", "messages"):
        value = get(canonical)
        if value is _ABSENT or (canonical == "text" and layout == "openai"):
            continue
        if canonical == "text" and isinstance(value, str):
            return {"text": value}, None
        if canonical == "messages" and _is_messages(value):
            messages = [{"role": m["role"], "content": m["content"]} for m in value]
            replies = [_reply(get(name), "role", "content", ("assistant",)) for name in ("chosen", "rejected")]
            return _outcome(messages, *replies, get("label"))
        return None, "missing_field"  # present, but not usable content
    return None, "missing_field" if mapping or layout else "missing_mapping"


def _is_messages(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(m, Mapping) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
            for m in value
        )
    )


def _reply(value: Any, role_key: str, content_key: str, assistant: Sequence[str]) -> Any:
    """A candidate reply as text: it may be given as a string or as an assistant's message.
    Anything else is returned as it is, to be refused."""
    if isinstance(value, Mapping) and value.get(role_key) in assistant and isinstance(value.get(content_key), str):
        return value[content_key]
    return value


def _outcome(messages: list[dict[str, str]], chosen: Any, rejected: Any, label: Any) -> Payload:
    """A conversation, with what makes it a preference (a better and a worse reply) or
    feedback (a verdict on its last reply) when the record has that."""
    if chosen is _ABSENT and rejected is _ABSENT and label is _ABSENT:
        return {"messages": messages}, None
    if label is not _ABSENT:
        if chosen is not _ABSENT or rejected is not _ABSENT:
            return None, "ambiguous_record"
        return ({"messages": messages, "label": label}, None) if isinstance(label, bool) else (None, "missing_field")
    if all(isinstance(reply, str) and reply.strip() for reply in (chosen, rejected)):
        return {"messages": messages, "chosen": chosen, "rejected": rejected}, None
    return None, "missing_field"


def _alpaca(get: Callable[[str], Any]) -> Payload:
    """Alpaca: ``instruction`` (with ``input`` on the next line) is the user's turn and
    ``output`` the reply; ``history`` holds earlier [user, assistant] pairs. A preference
    has ``chosen`` and ``rejected``, or an ``output`` of [better, worse], and no reply."""
    instruction, extra, output = get("instruction"), get("input"), get("output")
    system, history = get("system"), get("history")
    parts = [part for part in (instruction, extra) if part is not _ABSENT]
    if instruction is _ABSENT or not all(isinstance(part, str) for part in parts):
        return None, "missing_field"
    messages: list[dict[str, str]] = []
    if system is not _ABSENT:
        if not isinstance(system, str):
            return None, "missing_field"
        if system:
            messages.append({"role": "system", "content": system})
    if history is not _ABSENT:
        pairs = history if isinstance(history, list) else None
        if pairs is None or not all(
            isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(turn, str) for turn in pair)
            for pair in pairs
        ):
            return None, "missing_field"
        for asked, answered in pairs:
            messages += [{"role": "user", "content": asked}, {"role": "assistant", "content": answered}]
    messages.append({"role": "user", "content": "\n".join(part for part in parts if part)})
    chosen, rejected = get("chosen"), get("rejected")
    if isinstance(output, list):  # the older layout of a preference: [better, worse]
        if len(output) != 2 or chosen is not _ABSENT or rejected is not _ABSENT:
            return None, "ambiguous_record" if len(output) == 2 else "missing_field"
        chosen, rejected, output = output[0], output[1], _ABSENT
    if chosen is not _ABSENT or rejected is not _ABSENT:
        if output is not _ABSENT and output != "":
            return None, "ambiguous_record"  # a reply as well as a better and a worse one
        return _outcome(messages, chosen, rejected, get("label"))
    if not isinstance(output, str) or not output:
        return None, "missing_field"
    messages.append({"role": "assistant", "content": output})
    return _outcome(messages, _ABSENT, _ABSENT, get("label"))


def _sharegpt(get: Callable[[str], Any]) -> Payload:
    """ShareGPT: ``conversations`` of ``{"from": "human" | "gpt" | "system", "value": ...}``."""
    turns, system = get("conversations"), get("system")
    if not isinstance(turns, list) or not turns or not all(
        isinstance(turn, Mapping) and isinstance(turn.get("from"), str) and isinstance(turn.get("value"), str)
        for turn in turns
    ):
        return None, "missing_field"
    if any(turn["from"] not in _SHAREGPT_ROLES for turn in turns):
        return None, "unsupported_role"  # e.g. function_call, observation: tool use is not read yet
    messages = [{"role": _SHAREGPT_ROLES[turn["from"]], "content": turn["value"]} for turn in turns]
    if system is not _ABSENT:
        if not isinstance(system, str):
            return None, "missing_field"
        if system and messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": system})
    replies = [_reply(get(name), "from", "value", ("gpt",)) for name in ("chosen", "rejected")]
    return _outcome(messages, *replies, get("label"))


def record_kind(record: Mapping[str, Any]) -> str:
    """What a canonical record holds: "text", "conversation", "preference" or "feedback"."""
    if "messages" not in record:
        return "text"
    return "preference" if "chosen" in record else "feedback" if "label" in record else "conversation"


def record_text(record: Mapping[str, Any]) -> str:
    """Everything a model would read of a record, as one text: for counting, not training."""
    if "text" in record:
        return record["text"]
    parts = [message["content"] for message in record.get("messages", ())]
    return "\n".join(parts + [record[key] for key in ("chosen", "rejected") if isinstance(record.get(key), str)])


def _json(path: Path, source: Source) -> Iterator[Item]:
    try:
        document = json.loads(_decode(path.read_bytes()))
    except ValueError:
        raise Reject("malformed_json") from None
    items = document if isinstance(document, list) else [document]
    for number, item in enumerate(items, start=1):
        payload, reason = _map_object(item, source)
        yield f"item {number}", payload, reason


def _jsonl(path: Path, source: Source) -> Iterator[Item]:
    with open(path, "rb") as lines:
        for number, raw in enumerate(lines, start=1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw.decode("utf-8-sig" if number == 1 else "utf-8"))
            except ValueError:  # includes UnicodeDecodeError
                yield f"line {number}", None, "malformed_json"
                continue
            payload, reason = _map_object(item, source)
            yield f"line {number}", payload, reason


def _pypdf():
    try:
        import pypdf
    except ImportError:
        raise Reject("extractor_unavailable") from None
    return pypdf


_DIGITS = re.compile(r"\d+")
_ROMAN = re.compile(r"[ivxlcdm]+", re.IGNORECASE)
_HYPHENS = "-\u2010\u00ad"
_SENTENCE_END = re.compile(r"[.!?\u3002\uff01\uff1f][\"'\u201d\u2019)\]]*$")
FURNITURE_LINES = 2  # lines at the top and at the bottom of a page that may be a header or a footer
FURNITURE_PAGES = 3  # a line is one only if it is there on at least this many pages
FURNITURE_SHARE = 0.3  # ... and on this share of the pages from its first to its last


def _furniture_key(line: str) -> str | None:
    """What a header, footer or page number has in common from page to page: its words,
    with the page number taken out."""
    line = " ".join(line.split())
    if not line or len(line) > 100:
        return None
    if _ROMAN.fullmatch(line):
        return "#"
    return _DIGITS.sub("#", line.lower())


def clean_pages(pages: Sequence[str]) -> str:
    """The text of a document from the text of its pages (I16).

    A PDF stores pages, not a text: each has its running header, footer and page number,
    and words are broken at line ends. Three things are undone, and nothing else is
    changed:

    - A line among the first or last two of a page is dropped when the same line, page
      number aside, is there on at least three pages and on at least three in ten of the
      pages between its first and its last. A running title is that dense; a heading
      such as "Chapter 4", which has the same shape once in every chapter, is not.
    - A word hyphenated at the end of a line is joined to its other half when that begins
      in lower case. A soft hyphen is always removed.
    - A page that ends in the middle of a sentence is followed by the next without a
      paragraph break.
    """
    layout = [[line for line in normalise(page).split("\n") if line.strip()] for page in pages]
    seen: dict[tuple[str, str], list[int]] = {}
    for number, lines in enumerate(layout):
        zones = {"top": lines[:FURNITURE_LINES], "bottom": lines[max(FURNITURE_LINES, len(lines) - FURNITURE_LINES):]}
        for zone, candidates in zones.items():
            for key in {_furniture_key(line) for line in candidates} - {None}:
                seen.setdefault((zone, key), []).append(number)
    furniture = {
        where for where, found in seen.items()
        if len(found) >= FURNITURE_PAGES and len(found) / (found[-1] - found[0] + 1) >= FURNITURE_SHARE
    }  # fmt: skip

    text = ""
    for lines in layout:
        top = [line for line in lines[:FURNITURE_LINES] if ("top", _furniture_key(line)) not in furniture]
        rest = lines[FURNITURE_LINES:]
        edge = max(0, len(rest) - FURNITURE_LINES)
        bottom = [line for line in rest[edge:] if ("bottom", _furniture_key(line)) not in furniture]
        kept = top + rest[:edge] + bottom
        if not kept:
            continue
        body = kept[0]
        for line in kept[1:]:
            body = _joined(body, line, "\n")
        text = _joined(text, body, "\n\n" if _SENTENCE_END.search(text) else "\n") if text else body
    return text.replace("\u00ad", "")


def _joined(before: str, after: str, separator: str) -> str:
    """``before`` and ``after`` with ``separator`` between them, or as one word when
    ``before`` ends with a word broken by a hyphen."""
    broken = len(before) > 1 and before[-1] in _HYPHENS and before[-2].isalpha() and after[:1].islower()
    return before[:-1] + after if broken else before + separator + after


def _pdf_notices(pages: Sequence[str], text: str) -> Iterator[Notice]:
    """What suggests a PDF was not read well (I17)."""
    empty = sum(1 for page in pages if not page.strip())
    if empty and empty / len(pages) >= 0.1:
        yield Notice("", "pages_without_text", f"{empty} of {len(pages)} pages have no text: scanned pages or pictures")
    filled = len(pages) - empty
    if filled >= 3 and len(text) / filled < 200:
        yield Notice("", "little_text", f"about {round(len(text) / filled)} characters a page: slides, or mostly pictures")
    unreadable = sum(1 for char in text if char == "\ufffd" or unicodedata.category(char) == "Co") + 5 * text.count("(cid:")
    if text and unreadable / len(text) > 0.01:
        yield Notice("", "garbled_text", f"{unreadable} characters could not be read: the PDF's fonts do not say what they are")
    words = text.split()
    single = sum(1 for word in words if len(word) == 1 and word.isalpha())
    if len(words) >= 50 and single / len(words) > 0.4:
        yield Notice("", "spaced_letters", f"{single} of {len(words)} words are single letters: the text was read letter by letter")


def _pdf(path: Path, source: Source) -> Iterator[Item]:
    pypdf = _pypdf()
    try:
        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted:
            raise Reject("encrypted")
        pages = [normalise(page.extract_text() or "") for page in reader.pages]
    except Reject:
        raise
    except Exception:  # pypdf raises many types on damaged files
        raise Reject("malformed_pdf") from None
    if not any(pages):
        raise Reject("needs_ocr")  # no text layer: an empty document would be worse than none
    text = clean_pages(pages)
    yield None, {"text": text}, None
    for notice in _pdf_notices(pages, text):
        yield None, None, notice


# ---- SGML (DocBook documentation sources) --------------------------------------------

_SGML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_SGML_DECLARATION = re.compile(r"<![^>\[]*(?:\[[^\]]*\])?[^>]*>", re.S)
_SGML_VERBATIM = re.compile(r"<(programlisting|screen|synopsis|literallayout)\b[^>]*>(.*?)</\1\s*>", re.S | re.I)
_SGML_CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.S)
_SGML_TITLE = re.compile(r"<title\b[^>]*>(.*?)</title\s*>", re.S | re.I)
_SGML_BLOCK = re.compile(
    r"</?(?:para|simpara|title|sect\d|section|chapter|appendix|refentry|refsect\d|refsection|refnamediv|refsynopsisdiv|"
    r"listitem|itemizedlist|orderedlist|variablelist|varlistentry|term|row|entry|table|informaltable|note|tip|warning|"
    r"caution|important|formalpara|example|blockquote|footnote|step|procedure|simplelist|member|indexterm|abstract|"
    r"refpurpose|refname|cmdsynopsis|tgroup|thead|tbody)\b[^>]*>", re.I)  # fmt: skip
_SGML_TAG = re.compile(r"<[^<>]*>")
_SGML_ENTITY = re.compile(r"&[A-Za-z][\w.-]*;")
_SGML_TOKEN = "\x00"


def sgml_text(markup: str) -> str:
    """The text of a DocBook SGML source file: what a reader of the built page would
    read. Paragraphs are separated by blank lines and re-flowed, since the source wraps
    them where its author's editor did; program listings and screens keep their lines,
    fenced as code. Tags are dropped, standard entities become their characters, and
    the others (which include other files) are dropped."""
    held: list[str] = []

    def keep(match: re.Match) -> str:
        code = _SGML_CDATA.sub(lambda inner: inner.group(1), match.group(2))
        code = html.unescape(_SGML_TAG.sub("", code)).strip("\n")
        fence = "````" if "```" in code else "```"
        held.append(f"{fence}\n{code}\n{fence}")
        return f"\n\n{_SGML_TOKEN}{len(held) - 1}{_SGML_TOKEN}\n\n"

    markup = _SGML_COMMENT.sub("", markup)
    markup = _SGML_VERBATIM.sub(keep, markup)
    markup = _SGML_CDATA.sub(lambda inner: html.escape(inner.group(1)), markup)
    markup = _SGML_DECLARATION.sub("", markup)
    markup = _SGML_BLOCK.sub("\n\n", markup)
    markup = _SGML_ENTITY.sub("", html.unescape(_SGML_TAG.sub("", markup)))
    blocks = (" ".join(block.split()) for block in re.split(r"\n\s*\n", markup))
    text = "\n\n".join(block for block in blocks if block)
    return re.sub(f"{_SGML_TOKEN}(\\d+){_SGML_TOKEN}", lambda token: held[int(token.group(1))], text)


def _sgml(path: Path, source: Source) -> Iterator[Item]:
    markup = _decode(path.read_bytes()).replace(_SGML_TOKEN, "").replace("\r\n", "\n").replace("\r", "\n")
    yield None, {"text": sgml_text(markup)}, None


# ---- XML and DOCX ---------------------------------------------------------------------

MAX_MEMBER_BYTES = 512 * 1024**2  # largest XML part read out of a .docx (guards against zip bombs)
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # legacy Office files, and encrypted OOXML


def _parse_xml(data: bytes, *, malformed: str = "malformed_xml") -> ElementTree.Element:
    """Parse XML that declares no entities of its own. Entity declarations are how XML
    bombs and external-file reads are built, and training text has no need for them."""

    def refuse(*_: Any) -> None:
        raise Reject("unsafe_xml")

    def qualified(name: str) -> str:  # expat gives "namespace}name"; ElementTree uses "{namespace}name"
        return "{" + name if "}" in name else name

    builder = ElementTree.TreeBuilder()
    parser = xml.parsers.expat.ParserCreate(namespace_separator="}")
    parser.buffer_text = True
    parser.EntityDeclHandler = refuse
    parser.StartElementHandler = lambda name, attributes: builder.start(
        qualified(name), {qualified(key): value for key, value in attributes.items()}
    )
    parser.EndElementHandler = lambda name: builder.end(qualified(name))
    parser.CharacterDataHandler = builder.data
    try:
        parser.Parse(data, True)
        return builder.close()
    except (xml.parsers.expat.ExpatError, AssertionError):
        raise Reject(malformed) from None


def _local(tag: Any) -> str:
    """An element's name without its namespace."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _xml_text(element: ElementTree.Element) -> str:
    """The text of an element. An element that mixes text with child elements is read as
    one run of inline text; an element holding only child elements puts each on its own line."""
    children = [child for child in element if isinstance(child.tag, str)]
    mixed = bool((element.text or "").strip()) or any((child.tail or "").strip() for child in children)
    if mixed or not children:
        return _SPACES.sub(" ", " ".join("".join(element.itertext()).split()))
    return "\n".join(text for text in map(_xml_text, children) if text)


def _xml(path: Path, source: Source) -> Iterator[Item]:
    root = _parse_xml(path.read_bytes())
    mapping = dict(source.mapping or {})
    record_tag, text_tag = mapping.get("record"), mapping.get("text")
    if record_tag is None:
        records = [root]
    else:
        records = [element for element in root.iter() if _local(element.tag) == record_tag]
        if not records:
            raise Reject("missing_field")
    for number, record in enumerate(records, start=1):
        locator = None if record_tag is None else f"{record_tag} {number}"
        if text_tag is None:
            yield locator, {"text": _xml_text(record)}, None
            continue
        parts = [_xml_text(element) for element in record.iter() if _local(element.tag) == text_tag]
        if parts:
            yield locator, {"text": "\n".join(part for part in parts if part)}, None
        else:
            yield locator, None, "missing_field"


_WORD_BREAKS = {"tab": "\t", "br": "\n", "cr": "\n"}


def _docx(path: Path, source: Source) -> Iterator[Item]:
    """Body text of a Word document: paragraphs and table cells, one per line. Headers,
    footers, footnotes and comments are separate parts and are not read; text deleted
    under tracked changes is not included."""
    with open(path, "rb") as file:
        if file.read(len(_OLE2_MAGIC)) == _OLE2_MAGIC:
            raise Reject("encrypted")  # a password-protected .docx is an OLE2 container, not a zip
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_MEMBER_BYTES:
                raise Reject("too_large")
            data = archive.read(info)
    except (zipfile.BadZipFile, KeyError, RuntimeError, NotImplementedError):
        raise Reject("malformed_docx") from None
    document = _parse_xml(data, malformed="malformed_docx")
    paragraphs = []
    for paragraph in document.iter():
        if _local(paragraph.tag) != "p":
            continue
        pieces = []
        for node in paragraph.iter():
            name = _local(node.tag)
            if name == "t":
                pieces.append(node.text or "")
            elif name in _WORD_BREAKS:
                pieces.append(_WORD_BREAKS[name])
        paragraphs.append("".join(pieces))
    yield None, {"text": "\n".join(paragraphs)}, None


def _doc(path: Path, source: Source) -> Iterator[Item]:
    raise Reject("needs_conversion")  # legacy binary Word: save it as .docx first (I10)
    yield  # pragma: no cover  (makes this a generator, like every extractor)


# ---- Tables: CSV, TSV, XLSX, XLS ------------------------------------------------------


def _content_column(header: Sequence[str], source: Source) -> str | None:
    """Why a table with this header cannot be read, or None if it can (I9). A table holds
    text, or Alpaca's columns; the other layouts nest their content, which a cell cannot."""
    mapping = source.mapping
    if source.format == "alpaca":
        return None if (mapping or {}).get("instruction", "instruction") in header else "missing_field"
    wanted = mapping.get("text") if mapping else "text"
    if source.format is not None or wanted is None or wanted not in header:
        return "missing_field" if mapping or source.format else "missing_mapping"
    return None


def _table_rows(rows: Iterator[Sequence[Any]], source: Source, where: str = "") -> Iterator[Item]:
    """Rows of one table, the first being the header. Wholly empty rows are not data."""
    header: list[str] | None = None
    for number, row in enumerate(rows, start=1):
        cells = ["" if cell is None else cell for cell in row]
        if not any(str(cell).strip() for cell in cells):
            continue
        if header is None:
            header = [str(cell).strip() for cell in cells]
            problem = _content_column(header, source)
            if problem:
                yield (where.strip() or None), None, problem
                return
            continue
        item = {name: cell for name, cell in zip(header, cells) if name}
        if source.format == "alpaca":  # an empty cell is a field that is not there
            item = {name: cell for name, cell in item.items() if cell != ""}
        payload, reason = _map_object(item, source)
        yield f"{where}row {number}", payload, reason


def _delimited(delimiter: str) -> Callable[[Path, Source], Iterator[Item]]:
    def extract(path: Path, source: Source) -> Iterator[Item]:
        text = _decode(path.read_bytes())
        csv.field_size_limit(2**31 - 1)
        try:
            yield from _table_rows(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter), source)
        except csv.Error:
            raise Reject("malformed_csv") from None

    return extract


def _xlsx(path: Path, source: Source) -> Iterator[Item]:
    try:
        import openpyxl
    except ImportError:
        raise Reject("extractor_unavailable") from None
    with open(path, "rb") as file:
        if file.read(len(_OLE2_MAGIC)) == _OLE2_MAGIC:
            raise Reject("encrypted")
    try:
        workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    except Exception:  # openpyxl raises many types on damaged files
        raise Reject("malformed_spreadsheet") from None
    try:
        for sheet in workbook.worksheets:
            yield from _table_rows(sheet.iter_rows(values_only=True), source, f"sheet {sheet.title} ")
    finally:
        workbook.close()


def _xls(path: Path, source: Source) -> Iterator[Item]:
    try:
        import xlrd
    except ImportError:
        raise Reject("extractor_unavailable") from None
    try:
        workbook = xlrd.open_workbook(str(path))
    except Exception:  # xlrd raises many types on damaged or encrypted files
        raise Reject("malformed_spreadsheet") from None
    for sheet in workbook.sheets():
        rows = (sheet.row_values(index) for index in range(sheet.nrows))
        yield from _table_rows(rows, source, f"sheet {sheet.name} ")


def _library_version(module: str, own: str = "1") -> Callable[[], str]:
    """Extractor version that includes the library's, since a new release may read differently (I2)."""

    def version() -> str:
        try:
            library = __import__(module)
        except ImportError:
            return own
        return f"{own}+{module}-{getattr(library, '__version__', getattr(library, '__VERSION__', 'unknown'))}"

    return version


_TEXT = Extractor("text", lambda: "1", _text)
_HTML = Extractor("html", lambda: "1", _html)

EXTRACTORS: dict[str, Extractor] = {
    ".txt": _TEXT,
    ".text": _TEXT,
    ".md": _TEXT,
    ".markdown": _TEXT,
    ".rst": _TEXT,
    ".html": _HTML,
    ".htm": _HTML,
    # Version 2 reads chosen, rejected and label beside messages, which version 1 ignored.
    ".json": Extractor("json", lambda: "2", _json),
    ".jsonl": Extractor("jsonl", lambda: "2", _jsonl),
    ".ndjson": Extractor("jsonl", lambda: "2", _jsonl),
    # Version 2 removes running headers, footers and page numbers and joins hyphenated words.
    ".pdf": Extractor("pdf", _library_version("pypdf", "2"), _pdf),
    ".docx": Extractor("docx", lambda: "1", _docx),
    ".doc": Extractor("doc", lambda: "1", _doc),
    ".xml": Extractor("xml", lambda: "1", _xml),
    ".sgml": Extractor("sgml", lambda: "1", _sgml),
    ".csv": Extractor("csv", lambda: "1", _delimited(",")),
    ".tsv": Extractor("csv", lambda: "1", _delimited("\t")),
    ".xlsx": Extractor("xlsx", _library_version("openpyxl"), _xlsx),
    ".xlsm": Extractor("xlsx", _library_version("openpyxl"), _xlsx),
    ".xls": Extractor("xls", _library_version("xlrd"), _xls),
}


# -------------------------------------------------------------------------- conversion


def _corpus(name: str | None):
    """The converter of a collection, or None for a source that has none."""
    if name not in CORPORA:
        return None
    from llmframework import corpora  # here, not at the top: it builds on this module

    return corpora.BY_NAME[name]


# ------------------------------------------------------------------------------ archives
#
# A source may be an archive (I21): what is in it is read as the files of a folder would
# be, without the archive being unpacked by hand. One member at a time is on disk.

_TAR_ENDINGS = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
ARCHIVE_ENDINGS = (".zip", ".7z", *_TAR_ENDINGS)
NO_SEVEN_ZIP = (
    "reading a .7z archive needs the 7-Zip program (7z), which was not found: install it (https://www.7-zip.org; "
    "on Debian or Ubuntu, `apt install 7zip`), or unpack the archive and give the folder"
)
_ARCHIVE_ERRORS: tuple[type[BaseException], ...] = (zipfile.BadZipFile, tarfile.TarError, EOFError, zlib.error, NotImplementedError)
try:
    import lzma

    _ARCHIVE_ERRORS += (lzma.LZMAError,)
except ImportError:  # a Python built without it: .tar.xz then fails as unreadable
    pass


def archive_kind(path: Path | str) -> str | None:
    """``zip``, ``tar`` or ``7z`` for an archive this module reads, by its name; else None."""
    name = Path(path).name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith(".7z"):
        return "7z"
    return "tar" if name.endswith(_TAR_ENDINGS) else None


def seven_zip() -> str | None:
    """The 7-Zip program, if this machine has one: Python cannot read ``.7z`` itself."""
    for name in ("7z", "7zz", "7za", "7zr"):
        found = shutil.which(name)
        if found:
            return found
    for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        folder = os.environ.get(variable)
        if folder and (Path(folder) / "7-Zip" / "7z.exe").is_file():
            return str(Path(folder) / "7-Zip" / "7z.exe")
    return None


def _seven_zip(*arguments: str) -> subprocess.CompletedProcess:
    program = seven_zip()
    if program is None:
        raise ValueError(NO_SEVEN_ZIP)
    done = subprocess.run([program, *arguments], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")  # fmt: skip
    if done.returncode != 0:
        raise Reject("malformed_archive")
    return done


def _member_name(name: str) -> str:
    name = name.replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    return unicodedata.normalize("NFC", name.lstrip("/"))


def _member_hidden(name: str) -> bool:
    """In a folder whose name begins with a dot, or one an archiving tool added: never data."""
    return any(part.startswith(".") or part == "__MACOSX" for part in name.split("/")[:-1])


def archive_names(path: Path) -> Iterator[str]:
    """The names of the files in an archive, without reading what is in them."""
    kind = archive_kind(path)
    try:
        if kind == "zip":
            with zipfile.ZipFile(path) as archive:
                yield from (_member_name(info.filename) for info in archive.infolist() if not info.is_dir())
        elif kind == "tar":
            with tarfile.open(path, "r:*") as archive:
                yield from (_member_name(member.name) for member in archive if member.isfile())
        else:
            listed = _seven_zip("l", "-slt", "-ba", "-bd", str(path)).stdout
            blocks = [dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line) for block in listed.split("\n\n")]
            yield from (_member_name(block["Path"]) for block in blocks
                        if "Path" in block and block.get("Folder", "-") != "+" and not block.get("Attributes", "").startswith("D"))  # fmt: skip
    except _ARCHIVE_ERRORS:
        raise Reject("malformed_archive") from None


def archive_holds(path: Path, wanted: Callable[[str], bool]) -> bool:
    """Whether an archive has a file ``wanted`` accepts. An archive that cannot be listed
    is taken to: reading it then says what is wrong with it."""
    try:
        return any(wanted(name) for name in archive_names(path))
    except (Reject, OSError):
        return True


@contextlib.contextmanager
def open_member(path: Path, wanted: Callable[[str], bool]) -> Iterator[Any]:
    """The first file in an archive that ``wanted`` accepts, as a stream of bytes that is
    never unpacked to disk: for a member larger than the disk has room for."""
    kind = archive_kind(path)
    try:
        if kind == "zip":
            with zipfile.ZipFile(path) as archive:
                found = [info for info in archive.infolist() if not info.is_dir() and wanted(_member_name(info.filename))]
                if not found:
                    raise Reject("nothing_to_read")
                try:
                    stream = archive.open(found[0])
                except RuntimeError:  # zipfile: the member needs a password
                    raise Reject("encrypted") from None
                with stream:
                    yield stream
        elif kind == "tar":
            with tarfile.open(path, "r:*") as archive:
                for member in archive:
                    if member.isfile() and wanted(_member_name(member.name)):
                        with archive.extractfile(member) as stream:
                            yield stream
                        return
                raise Reject("nothing_to_read")
        else:
            named = [line[7:] for line in _seven_zip("l", "-slt", "-ba", "-bd", str(path)).stdout.splitlines()
                     if line.startswith("Path = ") and wanted(_member_name(line[7:]))]  # fmt: skip
            if not named:
                raise Reject("nothing_to_read")
            process = subprocess.Popen([seven_zip() or "7z", "e", "-so", "-bd", "-y", str(path), named[0]],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # fmt: skip
            try:
                yield process.stdout
            except BaseException:
                process.kill()  # the reader stopped early: nothing more is wanted from it
                raise
            finally:
                process.stdout.close()
                process.wait()
            if process.returncode != 0:
                raise Reject("malformed_archive")
    except _ARCHIVE_ERRORS:  # also what reading the stream raises, when the archive is cut short
        raise Reject("malformed_archive") from None


def _members(path: Path, work: Path) -> Iterator[tuple[str, Callable[[], Any]]]:
    """Each file in an archive: its name, and how to open it. ``.7z`` cannot be read a
    member at a time, so it is unpacked whole into ``work`` first."""
    kind = archive_kind(path)
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield _member_name(info.filename), lambda info=info: archive.open(info)
    elif kind == "tar":
        with tarfile.open(path, "r:*") as archive:
            for member in archive:
                if member.isfile():
                    yield _member_name(member.name), lambda member=member: archive.extractfile(member)
    else:
        unpacked = work / "unpacked"
        _seven_zip("x", "-y", "-bd", f"-o{unpacked}", str(path))
        for file in sorted(f for f in unpacked.rglob("*") if f.is_file()):
            yield _member_name(file.relative_to(unpacked).as_posix()), lambda file=file: open(file, "rb")


def archive_extractor(name: str, pick: Callable[[str], "Extractor | None | bool"]) -> Extractor:
    """An extractor for an archive: each file in it is read by the extractor ``pick``
    gives for its name (None: no reader, rejected as ``unsupported_format``; False: not
    for this conversion, passed over in silence). Every record says which file of the
    archive it came from."""

    def extract(path: Path, source: Source) -> Iterator[Item]:
        read = False
        with tempfile.TemporaryDirectory(prefix="llmframework-") as folder:
            work = Path(folder)
            (work / "member").mkdir()
            try:
                for member, opened in _members(path, work):
                    reader = False if _member_hidden(member) else pick(member)
                    if reader is False:
                        continue
                    read = True
                    if reader is None:
                        yield member, None, "unsupported_format"
                        continue
                    copy = work / "member" / (re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", member.rsplit("/", 1)[-1]) or "_")
                    gave = False
                    try:
                        try:
                            stream = opened()
                        except RuntimeError:  # zipfile: the member needs a password
                            raise Reject("encrypted") from None
                        with stream, open(copy, "wb") as out:
                            shutil.copyfileobj(stream, out)
                        for locator, payload, reason in reader.extract(copy, source):
                            gave = True
                            if isinstance(reason, Notice):
                                reason = dataclasses.replace(reason, detail=f"{member}: {reason.detail}")
                            elif not isinstance(reason, Tally) and not (reader.itemised and locator):
                                locator = f"{member}, {locator}" if locator else member
                            yield locator, payload, reason
                    except Reject as rejected:
                        gave = True
                        yield member, None, str(rejected)
                    except OSError:
                        gave = True
                        yield member, None, "unreadable"
                    finally:
                        with contextlib.suppress(OSError):
                            copy.unlink()
                    if not gave:
                        yield member, None, "empty"
            except _ARCHIVE_ERRORS:
                raise Reject("malformed_archive") from None
        if not read:
            raise Reject("nothing_to_read")

    return Extractor(name, lambda: "1", extract, itemised=True)


# An archive of ordinary documents: each file by the reader its own suffix has.
_ARCHIVE = archive_extractor("archive", lambda member: None if archive_kind(member) else EXTRACTORS.get(Path(member).suffix.lower()))


def _reader(path: Path) -> Extractor | None:
    return _ARCHIVE if archive_kind(path) else EXTRACTORS.get(path.suffix.lower())


def _hidden(file: Path, folder: Path) -> bool:
    """Inside a folder whose name begins with a dot, such as ``.git``: never training data."""
    return any(part.startswith(".") for part in file.relative_to(folder).parts[:-1])


def _expand(sources: Sequence[Source]) -> list[Source]:
    """One Source per file: directories are walked, and no file may be listed twice."""
    files: dict[str, Source] = {}
    for source in sources:
        path = Path(source.path)
        # No licence is recorded as UNKNOWN and quarantined (I6); a wrong one is an error (M7).
        blank = source.license is None or not str(source.license).strip()
        license_id = UNKNOWN_LICENSE if blank else canonical_license(source.license)
        if source.format is not None and source.format not in FORMATS:
            raise ValueError(f"unknown format {source.format!r}: it is one of {', '.join(FORMATS)}")
        corpus, options = _corpus(source.format), None
        if corpus is not None:
            options = corpus.settle(source.options or {}, path)
            found = corpus.find(path)
            if not found:
                raise ValueError(f"{path}: {corpus.nothing}")
        elif source.options:
            raise ValueError(f"options belong to a collection's converter: give a format of {', '.join(CORPORA)}")
        else:
            found = sorted(p for p in path.rglob("*") if p.is_file() and not _hidden(p, path)) if path.is_dir() else [path]
        if seven_zip() is None and any(archive_kind(file) == "7z" for file in found):
            raise ValueError(NO_SEVEN_ZIP)
        for file in found:
            key = os.path.normcase(os.path.abspath(file))
            if key in files:
                raise ValueError(f"{file} is listed more than once")
            files[key] = Source(Path(os.path.abspath(file)), license_id, source.mapping, source.format, options)
    return list(files.values())


def _relative_names(files: Sequence[Source], root: Path | None, folders: Sequence[Path] = ()) -> dict[Path, str]:
    """The path recorded for each file: relative to ``root`` (default: the deepest folder
    containing every input), so the result does not depend on where the corpus is mounted.
    ``folders`` are the folders of collections: a path in one starts at the folder given,
    so a repository's name is in the path of its files even when it is the only one."""
    if not files:
        return {}
    if root is None:
        try:
            root = Path(os.path.commonpath([str(f.path.parent) for f in files] + [str(folder) for folder in folders]))
        except ValueError:  # e.g. inputs on different drives
            return {f.path: unicodedata.normalize("NFC", f.path.as_posix()) for f in files}
    root = Path(os.path.abspath(root))
    names = {}
    for file in files:
        try:
            relative = file.path.relative_to(root)
        except ValueError:
            raise ValueError(f"{file.path} is not under the root {root}") from None
        names[file.path] = unicodedata.normalize("NFC", relative.as_posix())
    return names


def _slug(license_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", license_id)
    return slug if slug == license_id else f"{slug}-{sha256_bytes(license_id.encode())[:8]}"


class _ShardWriter:
    """Writes one licence's records to ``shards/<licence>-NNNNN.jsonl``, rolling over by size."""

    def __init__(self, out_dir: Path, license_id: str, max_bytes: int):
        self.out_dir, self.license, self.max_bytes = out_dir, license_id, max_bytes
        self.entries: list[dict[str, Any]] = []
        self._file = None
        self._size = 0

    def write(self, line: bytes, source: Mapping[str, Any], split: Mapping[str, Any] | None = None,
              options: Mapping[str, Any] | None = None) -> None:  # fmt: skip
        if self._file is None or (self._size and self._size + len(line) > self.max_bytes):
            self.close()
            path = f"shards/{_slug(self.license)}-{len(self.entries):05d}.jsonl"
            (self.out_dir / "shards").mkdir(parents=True, exist_ok=True)
            self._file, self._size = open(self.out_dir / path, "wb"), 0
            self.entries.append({"path": path, "license": self.license, "lineage": {"sources": [], "extractors": {}}})
        self._file.write(line)
        self._size += len(line)
        lineage = self.entries[-1]["lineage"]
        origin = {"path": source["path"], "sha256": source["sha256"]}
        if not lineage["sources"] or lineage["sources"][-1] != origin:
            lineage["sources"].append(origin)
        lineage["extractors"][source["extractor"]] = source["extractor_version"]
        if split:  # only where it changed what was written, so other shards are what they were
            lineage["split"] = dict(split)
        if options:  # what a collection's converter was told: part of what was done (I2)
            lineage.setdefault("options", {}).update(options)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def convert(
    sources: Sequence[Source],
    out_dir: Path,
    *,
    root: Path | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> IngestReport:
    """Extract, normalise and shard ``sources`` into ``out_dir``.

    Deterministic (I2), accounts for every input (I1), and never mixes licences in a shard.
    Writes ``shards/*.jsonl`` and ``manifest.json``. ``out_dir`` must not already hold
    shards: raises ``ManifestError(codes=["output_not_empty"])``. A source whose licence is
    not a licence identifier raises ``ManifestError(codes=["invalid_license"])`` before
    anything is written (M7).

    A file that yields no record gets exactly one whole-file rejection, unless a
    collection's options left it out, so
    ``discovered == converted + whole-file rejections + passed_over``.

    A text record longer than ``max_chars`` characters becomes several (I15), because a
    training stage cuts a record to its context length: about three characters for each
    token of the shortest ``max_seq_len`` the data will be trained at is safe. 0 never
    splits. Conversations, preferences and feedback are never split.
    """
    out_dir = Path(out_dir)
    if (out_dir / "shards").exists() and any((out_dir / "shards").iterdir()):
        unfinished = "" if (out_dir / "manifest.json").exists() else (
            ", and no manifest: a conversion stopped there after writing them. Run the same command with --finish to "
            "write its manifest without converting again")  # fmt: skip
        raise ManifestError(f"{out_dir} already contains shards{unfinished}", codes=["output_not_empty"])

    files = _expand(sources)
    names = _relative_names(files, root, [Path(os.path.abspath(source.path)) for source in sources
                                          if source.format in CORPORA and Path(source.path).is_dir()])  # fmt: skip
    files.sort(key=lambda f: names[f.path])  # the order of `sources` must not matter (I2)

    writers: dict[str, _ShardWriter] = {}
    rejections: list[Rejection] = []
    notices: list[Notice] = []
    left_out: dict[str, int] = {}
    converted = records = split = longest = passed_over = 0
    splitting = {"max_chars": max_chars, "version": SPLITTER_VERSION}

    for file in files:
        shown = str(file.path)
        corpus = _corpus(file.format)
        extractor = _reader(file.path) if corpus is None else corpus.reader(file.path)
        if extractor is None:
            rejections.append(Rejection(shown, None, "unsupported_format"))  # I7
            continue
        license_id = file.license
        told = None if corpus is None else {corpus.name: corpus.recorded(file.options)}
        written = tallied = 0
        partial: list[Rejection] = []
        try:
            origin = {
                "path": names[file.path],
                "sha256": sha256_file(file.path),  # I3
                "license": license_id,
                "extractor": extractor.name,
                "extractor_version": extractor.version(),
            }
            for position, (locator, payload, reason) in enumerate(extractor.extract(file.path, file)):
                if isinstance(reason, Notice):
                    notices.append(dataclasses.replace(reason, source=shown))
                    continue
                if isinstance(reason, Tally):
                    left_out[reason.reason] = left_out.get(reason.reason, 0) + reason.count
                    tallied += reason.count
                    continue
                parts: list[Mapping[str, Any]] = [] if payload is None else [payload]
                if payload is not None and "text" in payload:
                    parts = [{"text": piece} for piece in split_text(normalise(payload["text"]), max_chars)]
                    if not parts[0]["text"]:
                        parts, reason = [], "empty"
                    split += len(parts) > 1
                    longest = max([longest, *(len(part["text"]) for part in parts)])
                if not parts:
                    partial.append(Rejection(shown, locator, reason or "empty"))
                    continue
                for number, part in enumerate(parts):
                    # The first part is identified as an unsplit record always was, so the
                    # records of a short document are the ones they were before I15.
                    place = [origin["sha256"], position, part] if number == 0 else [origin["sha256"], position, number, part]
                    whence = origin if len(parts) == 1 else {**origin, "part": number + 1, "parts": len(parts)}
                    if extractor.itemised and locator:
                        whence = {**whence, "item": locator}
                    record = {"id": sha256_bytes(canonical_json(place).encode("utf-8")), **part, "source": whence}
                    writer = writers.get(license_id)
                    if writer is None:
                        writer = writers[license_id] = _ShardWriter(out_dir, license_id, max_shard_bytes)
                    writer.write(canonical_json(record).encode("utf-8") + b"\n", origin,
                                 splitting if len(parts) > 1 else None, told)  # fmt: skip
                    written += 1
        except Reject as rejected:
            partial.append(Rejection(shown, None, str(rejected)))
        except OSError:
            partial.append(Rejection(shown, None, "unreadable"))

        if written:
            converted += 1
            records += written
            rejections += partial
        elif tallied and not partial:
            passed_over += 1  # nothing wrong with it: the options left it out
        else:
            whole = [r for r in partial if r.locator is None]
            reasons = {r.reason for r in partial}
            if whole:
                rejections.append(whole[0])
            elif len(reasons) == 1:  # every item failed the same way: say it once, for the file
                rejections.append(Rejection(shown, None, reasons.pop()))
            else:
                rejections.append(Rejection(shown, None, "empty"))
                rejections += partial

    entries = []
    for license_id in sorted(writers):
        writers[license_id].close()
        entries += writers[license_id].entries
    out_dir.mkdir(parents=True, exist_ok=True)
    # What the manifest is made of, kept until it is written: if a shard cannot be read
    # back, the conversion is finished later from this and the shards (I22).
    (out_dir / UNFINISHED).write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
    manifest = _manifest_of(out_dir, entries)  # UNKNOWN licences are quarantined here (I6)
    return IngestReport(manifest, len(files), converted, records, tuple(rejections), tuple(notices), split, longest,
                        dict(sorted(left_out.items())), passed_over)  # fmt: skip


UNFINISHED = "conversion-unfinished.json"  # in a folder whose shards are written and whose manifest is not


def _manifest_of(out_dir: Path, entries: Sequence[Mapping[str, Any]]) -> Manifest:
    """Build the manifest of the shards in ``out_dir`` and write it. A shard that cannot
    be read back is said plainly, with how to go on: nothing has to be converted again."""
    try:
        manifest = build_manifest(out_dir, entries)
    except OSError as error:
        raise ManifestError(
            f"the shards are written, but one could not be read back to finish the manifest: {error}. "
            f"Nothing has to be converted again: when the file can be read, run the same command with --finish. "
            f"On Windows, \"Invalid argument\" or \"Permission denied\" for a file that was just written usually "
            f"means antivirus has blocked it, because text from the web can hold what a scanner takes for malware: "
            f"look in Windows Security, under Protection history",
            codes=["shard_unreadable"],
        ) from None
    save_manifest(manifest, out_dir / "manifest.json")
    with contextlib.suppress(OSError):
        (out_dir / UNFINISHED).unlink()
    return manifest


def finish(out_dir: Path, sources: Sequence[Source] = (), *, root: Path | None = None,
           max_chars: int = DEFAULT_MAX_CHARS) -> Manifest:  # fmt: skip
    """Write the manifest of a conversion that wrote its shards and then stopped (I22).

    What the manifest is made of is read from the file the conversion left; a folder
    written before there was such a file has it rebuilt from the shards themselves, whose
    records carry where each came from. ``sources``, the ones the conversion was given,
    are then needed only for a collection's options, which records do not carry.
    Nothing is converted, and no source is read."""
    out_dir = Path(out_dir)
    shards = sorted((out_dir / "shards").glob("*.jsonl")) if (out_dir / "shards").is_dir() else []
    if (out_dir / "manifest.json").exists():
        raise ManifestError(f"{out_dir} has its manifest: the conversion is finished", codes=["output_not_empty"])
    if not shards:
        raise ManifestError(f"{out_dir} holds no shards: there is no conversion to finish", codes=["nothing_to_finish"])
    try:
        entries = json.loads((out_dir / UNFINISHED).read_text(encoding="utf-8"))["entries"]
    except (OSError, ValueError, KeyError, TypeError):
        entries = None
    if entries is None:
        told: dict[str, dict[str, Any]] = {}
        if sources:
            files = _expand(sources)
            names = _relative_names(files, root, [Path(os.path.abspath(source.path)) for source in sources
                                                  if source.format in CORPORA and Path(source.path).is_dir()])  # fmt: skip
            for file in files:
                corpus = _corpus(file.format)
                if corpus is not None:
                    told[names[file.path]] = {corpus.name: corpus.recorded(file.options)}
        entries = []
        try:
            for shard in shards:
                lineage: dict[str, Any] = {"sources": [], "extractors": {}}
                license_id = None
                with open(shard, "rb") as lines:
                    for line in lines:
                        if not line.strip():
                            continue
                        source = json.loads(line)["source"]
                        license_id = license_id or source.get("license") or UNKNOWN_LICENSE
                        origin = {"path": source["path"], "sha256": source["sha256"]}
                        if not lineage["sources"] or lineage["sources"][-1] != origin:
                            lineage["sources"].append(origin)
                            if origin["path"] in told:
                                lineage.setdefault("options", {}).update(told[origin["path"]])
                        lineage["extractors"][source["extractor"]] = source["extractor_version"]
                        if "parts" in source:
                            lineage["split"] = {"max_chars": max_chars, "version": SPLITTER_VERSION}
                entries.append({"path": f"shards/{shard.name}", "license": license_id, "lineage": lineage})
        except (ValueError, KeyError, TypeError):
            raise ManifestError(f"{shard} is not a shard this tool wrote, or is cut short: convert again into a new folder",
                                codes=["shard_unreadable"]) from None  # fmt: skip
        except OSError as error:
            raise ManifestError(f"{shard} cannot be read ({error}). If antivirus has blocked or removed it, allow or "
                                f"restore it there first, then run this again", codes=["shard_unreadable"]) from None  # fmt: skip
    return _manifest_of(out_dir, entries)


def read_records(manifest: Manifest, root: Path) -> Iterator[dict]:
    """Yield the canonical records of every shard listed in ``manifest``, in manifest order.

    This is for inspection: it reads quarantined shards too. Training goes through
    ``DeterministicLoader``, which never does.
    """
    for shard in manifest.shards:
        with open(Path(root) / shard.path, "rb") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)


class RecordStore:
    """Random access to records by the addresses ``DeterministicLoader`` yields:
    ``(shard sha256, record index)``. Line offsets are indexed per shard on first use."""

    def __init__(self, manifest: Manifest, root: Path):
        self._root = Path(root)
        self._paths = {shard.sha256: shard.path for shard in manifest.shards}
        self._offsets: dict[str, list[int]] = {}

    def get(self, address: tuple[str, int]) -> dict:
        sha256, index = address
        if sha256 not in self._paths:
            raise KeyError(f"no shard {sha256[:12]}… in this manifest")
        path = self._root / self._paths[sha256]
        if sha256 not in self._offsets:
            offsets, position = [], 0
            with open(path, "rb") as lines:
                for line in lines:
                    if line.strip():
                        offsets.append(position)
                    position += len(line)
            self._offsets[sha256] = offsets
        with open(path, "rb") as lines:
            lines.seek(self._offsets[sha256][index])
            return json.loads(lines.readline())
