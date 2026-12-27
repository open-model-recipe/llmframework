"""Fetch raw training data from where it is published, into the project's raw folders.

``github``: the most-starred public repositories that match a search, each as the
archive of its default branch, with a sources file that records every repository's own
licence, so that ``convert --sources`` reads their documentation (``--format docs``)
and a recipe's allow-list decides what is trained on.

Where things go is fixed (``folders``): raw data under ``raw/`` and ``raw-held-out/``,
converted data under ``data/`` and ``eval/``. One repository in every few is put in the
held-out folder, so a model is judged on projects it was not trained on.

Nothing is unpacked: ``convert`` reads archives as they are. A run that is stopped, or
that GitHub stops, is continued by the same command: what is already there is kept.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from llmframework.errors import ManifestError
from llmframework.licenses import canonical_license

# ------------------------------------------------------------------ where things go

RAW = "raw"  # raw training data: what you bring, and what `fetch` downloads
RAW_HELD_OUT = "raw-held-out"  # raw data kept aside to judge a model with
DATA = "data"  # converted training data, written by `convert`
EVAL = "eval"  # converted held-out data, written by `convert`
CONVERTED = {RAW: DATA, RAW_HELD_OUT: EVAL}

_FILE_ENDINGS = (".tar.gz", ".tar.bz2", ".tar.xz")


def _name(path: Path) -> str:
    """What a raw file or folder is called without its endings: ``stackoverflow.com.7z`` is ``stackoverflow.com``."""
    if path.is_dir():
        return path.name
    for ending in _FILE_ENDINGS:
        if path.name.lower().endswith(ending):
            return path.name[: -len(ending)]
    return path.stem or path.name


def converted_folder(sources: Sequence[Path], *, held_out: bool = False, base: Path | None = None) -> Path:
    """Where ``convert`` writes what it makes of ``sources`` when it is not told: ``data/<name>``
    for what is under ``raw/``, ``eval/<name>`` for what is under ``raw-held-out/`` (or is the
    held-out part of a collection), where ``<name>`` is the first folder or file below the raw
    folder; the whole of ``raw/`` goes to ``data`` itself. Raises ``ValueError`` when the
    sources do not settle one folder."""
    base = (base or Path.cwd()).resolve()
    found = set()
    for source in sources:
        path = (base / source).resolve()
        for raw, converted in CONVERTED.items():
            try:
                below = path.relative_to(base / raw)
            except ValueError:
                continue
            first = below.parts[0] if below.parts else None
            name = None if first is None else _name(base / raw / first)
            found.add((EVAL if held_out else converted, name))
            break
        else:
            raise ValueError(
                f"{source} is not under {RAW}/ or {RAW_HELD_OUT}/ of this folder, so there is no folder its "
                f"converted data belongs in: give --out DIR, or keep raw data in {RAW}/ (converted into {DATA}/) "
                f"and held-out raw data in {RAW_HELD_OUT}/ (converted into {EVAL}/)"
            )
    if len(found) != 1:
        raise ValueError("these sources would be converted into more than one folder ("
                         + ", ".join(sorted(Path(top, name or "").as_posix() for top, name in found))
                         + "): convert them one at a time, or give --out DIR")  # fmt: skip
    ((top, name),) = found
    return Path(top) if name is None else Path(top) / name


# ------------------------------------------------------------------ GitHub

SEARCH = "https://api.github.com/search/repositories"
ARCHIVE = "https://github.com/{name}/archive/refs/heads/{branch}.tar.gz"
USER_AGENT = "llmframework"  # GitHub asks every client to name itself; nothing about the user is sent
MOST = 1000  # GitHub's search gives no more than this many results for one query
PAGE = 100
FOLDER = "github"
SOURCES_FILE = "sources.json"
LISTING_FILE = "repositories.json"
# An owner is letters, digits and hyphens; a repository's name may hold dots, but is never "." or "..".
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/(?!\.{1,2}$)[A-Za-z0-9_.-]+")
_CHUNK = 1 << 20


class FetchError(ValueError):
    """What was asked for could not be fetched; the message says why and what to do."""


@dataclass(frozen=True)
class Repository:
    name: str  # owner/repository
    stars: int
    license: str | None  # its SPDX identifier, or None when GitHub could not name one
    branch: str
    size_kb: int  # what GitHub says the repository takes, history included: an upper bound on its archive

    @property
    def file(self) -> str:
        return self.name.replace("/", "__") + ".tar.gz"

    @property
    def url(self) -> str:
        return f"https://github.com/{self.name}"


@dataclass
class FetchReport:
    listed: int = 0
    fetched: list[str] = field(default_factory=list)  # downloaded by this run
    kept: list[str] = field(default_factory=list)  # already there
    held_out: list[str] = field(default_factory=list)  # of both, those in the held-out folder
    skipped: dict[str, str] = field(default_factory=dict)  # repository -> why
    bytes: int = 0
    stopped: str | None = None  # why the run ended early, if it did


def _open(url: str, headers: Mapping[str, str]):
    return urllib.request.urlopen(urllib.request.Request(url, headers=dict(headers)), timeout=60)  # noqa: S310 (https only)


def _licence(item: Mapping[str, Any]) -> str | None:
    found = (item.get("license") or {}).get("spdx_id")
    if not found or found == "NOASSERTION":
        return None
    try:
        return canonical_license(found)
    except ManifestError:
        return None


def query(*, language: str | None = None, topic: str | None = None, min_stars: int = 1) -> str:
    parts = [f"stars:>={max(int(min_stars), 0)}", "archived:false"]
    for name, value in (("language", language), ("topic", topic)):
        if value:
            if not re.fullmatch(r"[A-Za-z0-9+#. _-]+", value):
                raise FetchError(f"--{name} is a name such as python or c++, not {value!r}")
            parts.append(f'{name}:"{value}"' if " " in value else f"{name}:{value}")
    return " ".join(parts)


def search(top: int, *, language: str | None = None, topic: str | None = None, min_stars: int = 1,
           token: str | None = None, open_url: Callable[..., Any] | None = None,
           sleep: Callable[[float], None] | None = None) -> list[Repository]:  # fmt: skip
    """The ``top`` most-starred repositories that match, most stars first."""
    open_url, sleep = open_url or _open, sleep or time.sleep
    if not 1 <= top <= MOST:
        raise FetchError(f"--top is from 1 to {MOST}: GitHub's search lists no more than {MOST} repositories for one "
                         f"query. For more, run the command again with another --language or --topic")  # fmt: skip
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    wanted = query(language=language, topic=topic, min_stars=min_stars)
    found: dict[str, Repository] = {}
    for page in range(1, MOST // PAGE + 1):
        if len(found) >= top:
            break
        if page > 1:
            sleep(2.0 if token else 7.0)  # without a token GitHub allows ten searches a minute
        address = SEARCH + "?" + urllib.parse.urlencode({"q": wanted, "sort": "stars", "order": "desc", "per_page": PAGE, "page": page})
        try:
            with open_url(address, headers) as reply:
                items = json.loads(reply.read().decode("utf-8")).get("items") or []
        except urllib.error.HTTPError as error:
            raise FetchError(_refused(error, "the search")) from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise FetchError(f"GitHub's search could not be read: {error}") from None
        for item in items:
            name = str(item.get("full_name") or "")
            if _REPOSITORY.fullmatch(name) and name not in found:
                found[name] = Repository(name, int(item.get("stargazers_count") or 0), _licence(item),
                                         str(item.get("default_branch") or "main"), int(item.get("size") or 0))  # fmt: skip
        if len(items) < PAGE:
            break
    return list(found.values())[:top]


def _refused(error: urllib.error.HTTPError, what: str) -> str:
    if error.code in (403, 429):
        return (f"GitHub is limiting requests ({what} was refused with {error.code}). Wait a few minutes and run the "
                f"same command again: what is already downloaded is kept. A GITHUB_TOKEN in the environment raises the limit")  # fmt: skip
    if error.code == 401:
        return "GitHub refused the GITHUB_TOKEN in the environment: correct it, or unset it"
    return f"GitHub answered {what} with {error.code} {error.reason}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(repository: Repository, target: Path, limit: int, open_url: Callable[..., Any]) -> tuple[int, str]:
    """The archive of the repository's default branch, written to ``target`` whole or not at
    all. Returns its size and SHA-256. Raises ``FetchError`` if it is larger than ``limit`` bytes."""
    address = ARCHIVE.format(name=repository.name, branch=urllib.parse.quote(repository.branch, safe="/"))
    part = target.with_name(target.name + ".part")
    digest, size = hashlib.sha256(), 0
    try:
        with open_url(address, {"User-Agent": USER_AGENT}) as reply, open(part, "wb") as file:
            for chunk in iter(lambda: reply.read(_CHUNK), b""):
                size += len(chunk)
                if size > limit:
                    raise FetchError("larger than --max-mb")
                digest.update(chunk)
                file.write(chunk)
        os.replace(part, target)
    finally:
        if part.exists():
            part.unlink()
    return size, digest.hexdigest()


def _read_listing(folder: Path) -> dict[str, dict[str, Any]]:
    try:
        entries = json.loads((folder / LISTING_FILE).read_text(encoding="utf-8"))
        return {entry["name"]: entry for entry in entries if isinstance(entry, dict) and "name" in entry}
    except (OSError, ValueError, TypeError):
        return {}


def _write_listing(folder: Path, entries: Mapping[str, Mapping[str, Any]]) -> None:
    """``repositories.json`` (what each archive is and where it came from) and ``sources.json``
    (what ``convert --sources`` reads: each archive with its own licence), most stars first."""
    present = sorted((entry for entry in entries.values() if (folder / entry["file"]).is_file()),
                     key=lambda entry: (-int(entry["stars"]), entry["name"]))  # fmt: skip
    if not present and not folder.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    sources = [{"path": entry["file"], "license": entry["license"], "format": "docs"} for entry in present]
    for name, content in ((LISTING_FILE, present), (SOURCES_FILE, sources)):
        (folder / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def held_out(repositories: Sequence[Repository], every: int) -> set[str]:
    """One repository in ``every``, counted down the list: the same ones whatever else is fetched."""
    return set() if every < 2 else {repository.name for index, repository in enumerate(repositories) if index % every == every - 1}


def select(repositories: Sequence[Repository], *, licenses: Sequence[str] | None = None,
           max_mb: int = 500) -> tuple[list[Repository], dict[str, str]]:  # fmt: skip
    """Those that can be used, and for the others why not."""
    allowed = None if not licenses else {canonical_license(name) for name in licenses}
    chosen, skipped = [], {}
    for repository in repositories:
        if repository.license is None:
            skipped[repository.name] = "no licence GitHub can name: nothing says its text may be used"
        elif allowed is not None and repository.license not in allowed:
            skipped[repository.name] = f"its licence is {repository.license}, which --license does not list"
        elif repository.size_kb > max_mb * 1024:
            skipped[repository.name] = f"about {repository.size_kb // 1024} MB, more than --max-mb {max_mb}"
        else:
            chosen.append(repository)
    return chosen, skipped


def fetch_github(top: int, *, base: Path | None = None, language: str | None = None, topic: str | None = None,
                 min_stars: int = 1, licenses: Sequence[str] | None = None, max_mb: int = 500, held_out_every: int = 10,
                 token: str | None = None, open_url: Callable[..., Any] | None = None,
                 sleep: Callable[[float], None] | None = None, say: Callable[[str], None] | None = None) -> FetchReport:  # fmt: skip
    """Download the ``top`` most-starred repositories that match into ``raw/github`` and
    ``raw-held-out/github`` of ``base`` (default: the current folder)."""
    if max_mb < 1 or held_out_every < 0:
        raise FetchError("--max-mb is at least 1, and --held-out-every is 0 (none) or 2 or more")
    base = base or Path.cwd()
    open_url, sleep = open_url or _open, sleep or time.sleep
    say = say or (lambda text: None)
    report = FetchReport()
    listed = search(top, language=language, topic=topic, min_stars=min_stars, token=token, open_url=open_url, sleep=sleep)
    report.listed = len(listed)
    chosen, report.skipped = select(listed, licenses=licenses, max_mb=max_mb)
    aside = held_out(chosen, held_out_every)
    folders = {False: base / RAW / FOLDER, True: base / RAW_HELD_OUT / FOLDER}
    listings = {kept: _read_listing(folder) for kept, folder in folders.items()}
    try:
        for index, repository in enumerate(chosen):
            kept_aside = repository.name in aside
            folder, listing = folders[kept_aside], listings[kept_aside]
            target = folder / repository.file
            entry = listing.get(repository.name)
            if entry and target.is_file() and target.stat().st_size == entry.get("bytes"):
                report.kept.append(repository.name)
            else:
                folder.mkdir(parents=True, exist_ok=True)
                say(f"[{index + 1}/{len(chosen)}] {repository.name}  ({repository.stars} stars, {repository.license})")
                try:
                    size, sha256 = _download(repository, target, max_mb * 1024 * 1024, open_url)
                except FetchError as error:
                    report.skipped[repository.name] = str(error)
                    continue
                except urllib.error.HTTPError as error:
                    if error.code in (403, 429):
                        report.stopped = _refused(error, f"the download of {repository.name}")
                        break
                    report.skipped[repository.name] = f"its archive could not be downloaded ({error.code} {error.reason})"
                    continue
                except (urllib.error.URLError, OSError) as error:
                    report.stopped = f"the download of {repository.name} failed ({error}). Run the same command again to continue"
                    break
                listing[repository.name] = {"name": repository.name, "url": repository.url, "stars": repository.stars,
                                            "license": repository.license, "branch": repository.branch,
                                            "file": repository.file, "bytes": size, "sha256": sha256}  # fmt: skip
                report.fetched.append(repository.name)
                report.bytes += size
                sleep(1.0)
            if kept_aside:
                report.held_out.append(repository.name)
    finally:
        for kept, folder in folders.items():
            _write_listing(folder, listings[kept])
    return report


def listed_sources(folder: Path) -> Iterator[dict[str, Any]]:
    """The entries of a folder's ``repositories.json``."""
    yield from _read_listing(folder).values()
