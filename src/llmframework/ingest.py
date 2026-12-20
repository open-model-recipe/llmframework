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
"""

from __future__ import annotations

import csv
import html.parser
import io
import json
import os
import re
import unicodedata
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
    format: str | None = None


@dataclass(frozen=True)
class Rejection:
    source: str  # path of the input file
    locator: str | None  # e.g. "line 2"; None when the whole file was rejected
    # "malformed_json" | "not_an_object" | "missing_mapping" | "missing_field" | "needs_ocr" |
    # "unsupported_format" | "empty" | "undecodable" | "unreadable" | "malformed_pdf" |
    # "malformed_docx" | "malformed_xml" | "malformed_csv" | "malformed_spreadsheet" | "unsafe_xml" |
    # "too_large" | "encrypted" | "extractor_unavailable" | "needs_conversion" |
    # "unsupported_role" | "ambiguous_record"
    reason: str


@dataclass(frozen=True)
class IngestReport:
    manifest: Manifest
    discovered: int  # input files seen
    converted: int  # input files that produced at least one record
    records: int
    rejections: tuple[Rejection, ...]


class Reject(Exception):
    """Raised by an extractor to reject a whole file; the argument is the reason code."""


# An extractor yields (locator, payload, reason): a payload (the content of a record, in
# one of the four kinds above) for a record, or a reason code for an item it rejects.
Item = tuple[str | None, Mapping[str, Any] | None, str | None]


@dataclass(frozen=True)
class Extractor:
    name: str
    version: Callable[[], str]  # called lazily: it may need to import an optional library
    extract: Callable[[Path, Source], Iterator[Item]]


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


FORMATS = ("alpaca", "sharegpt", "openai")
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
    yield None, {"text": "\n\n".join(page for page in pages if page)}, None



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


def _library_version(module: str) -> Callable[[], str]:
    """Extractor version that includes the library's, since a new release may read differently (I2)."""

    def version() -> str:
        try:
            library = __import__(module)
        except ImportError:
            return "1"
        return f"1+{module}-{getattr(library, '__version__', getattr(library, '__VERSION__', 'unknown'))}"

    return version


_TEXT = Extractor("text", lambda: "1", _text)
_HTML = Extractor("html", lambda: "1", _html)

EXTRACTORS: dict[str, Extractor] = {
    ".txt": _TEXT,
    ".text": _TEXT,
    ".md": _TEXT,
    ".markdown": _TEXT,
    ".html": _HTML,
    ".htm": _HTML,
    # Version 2 reads chosen, rejected and label beside messages, which version 1 ignored.
    ".json": Extractor("json", lambda: "2", _json),
    ".jsonl": Extractor("jsonl", lambda: "2", _jsonl),
    ".ndjson": Extractor("jsonl", lambda: "2", _jsonl),
    ".pdf": Extractor("pdf", _library_version("pypdf"), _pdf),
    ".docx": Extractor("docx", lambda: "1", _docx),
    ".doc": Extractor("doc", lambda: "1", _doc),
    ".xml": Extractor("xml", lambda: "1", _xml),
    ".csv": Extractor("csv", lambda: "1", _delimited(",")),
    ".tsv": Extractor("csv", lambda: "1", _delimited("\t")),
    ".xlsx": Extractor("xlsx", _library_version("openpyxl"), _xlsx),
    ".xlsm": Extractor("xlsx", _library_version("openpyxl"), _xlsx),
    ".xls": Extractor("xls", _library_version("xlrd"), _xls),
}


# -------------------------------------------------------------------------- conversion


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
        found = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        for file in found:
            key = os.path.normcase(os.path.abspath(file))
            if key in files:
                raise ValueError(f"{file} is listed more than once")
            files[key] = Source(Path(os.path.abspath(file)), license_id, source.mapping, source.format)
    return list(files.values())


def _relative_names(files: Sequence[Source], root: Path | None) -> dict[Path, str]:
    """The path recorded for each file: relative to ``root`` (default: the deepest folder
    containing every input), so the result does not depend on where the corpus is mounted."""
    if not files:
        return {}
    if root is None:
        try:
            root = Path(os.path.commonpath([str(f.path.parent) for f in files]))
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

    def write(self, line: bytes, source: Mapping[str, str]) -> None:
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
) -> IngestReport:
    """Extract, normalise and shard ``sources`` into ``out_dir``.

    Deterministic (I2), accounts for every input (I1), and never mixes licences in a shard.
    Writes ``shards/*.jsonl`` and ``manifest.json``. ``out_dir`` must not already hold
    shards: raises ``ManifestError(codes=["output_not_empty"])``. A source whose licence is
    not a licence identifier raises ``ManifestError(codes=["invalid_license"])`` before
    anything is written (M7).

    A file that yields no record gets exactly one whole-file rejection, so
    ``discovered == converted + whole-file rejections``.
    """
    out_dir = Path(out_dir)
    if (out_dir / "shards").exists() and any((out_dir / "shards").iterdir()):
        raise ManifestError(f"{out_dir} already contains shards", codes=["output_not_empty"])

    files = _expand(sources)
    names = _relative_names(files, root)
    files.sort(key=lambda f: names[f.path])  # the order of `sources` must not matter (I2)

    writers: dict[str, _ShardWriter] = {}
    rejections: list[Rejection] = []
    converted = records = 0

    for file in files:
        shown = str(file.path)
        extractor = EXTRACTORS.get(file.path.suffix.lower())
        if extractor is None:
            rejections.append(Rejection(shown, None, "unsupported_format"))  # I7
            continue
        license_id = file.license
        written = 0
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
                if payload is not None and "text" in payload:
                    payload = {"text": normalise(payload["text"])}
                    if not payload["text"]:
                        payload, reason = None, "empty"
                if payload is None:
                    partial.append(Rejection(shown, locator, reason or "empty"))
                    continue
                identity = canonical_json([origin["sha256"], position, payload]).encode("utf-8")
                record = {"id": sha256_bytes(identity), **payload, "source": origin}
                writer = writers.get(license_id)
                if writer is None:
                    writer = writers[license_id] = _ShardWriter(out_dir, license_id, max_shard_bytes)
                writer.write(canonical_json(record).encode("utf-8") + b"\n", origin)
                written += 1
        except Reject as rejected:
            partial.append(Rejection(shown, None, str(rejected)))
        except OSError:
            partial.append(Rejection(shown, None, "unreadable"))

        if written:
            converted += 1
            records += written
            rejections += partial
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
    manifest = build_manifest(out_dir, entries)  # UNKNOWN licences are quarantined here (I6)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, out_dir / "manifest.json")
    return IngestReport(manifest, len(files), converted, records, tuple(rejections))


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
