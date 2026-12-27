"""Fetching published raw data, and the folders raw and converted data are kept in.

Nothing here reaches the network: GitHub is played by a function that answers the
addresses the code asks for.
"""

from __future__ import annotations

import io
import json
import tarfile
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

from llmframework import fetch
from llmframework.cli import main
from llmframework.manifest import load_manifest

TEXT = "This page explains how the project is installed, configured and run, in enough words to be worth keeping. "


def archive(name: str) -> bytes:
    """What GitHub serves for a repository: a .tar.gz with one folder, holding documentation and code."""
    held = io.BytesIO()
    with tarfile.open(fileobj=held, mode="w:gz") as tar:
        for path, text in ((f"{name}-main/README.md", f"# {name}\n\n{TEXT * 3}"), (f"{name}-main/docs/guide.rst", f"Guide\n=====\n\n{TEXT * 4}"),
                           (f"{name}-main/src/code.py", "print('not documentation')\n" * 20), (f"{name}-main/LICENSE", "terms " * 50)):  # fmt: skip
            data = text.encode("utf-8")
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return held.getvalue()


def item(name, stars, licence="MIT", size=100, branch="main"):
    return {"full_name": name, "stargazers_count": stars, "license": None if licence is None else {"spdx_id": licence},
            "default_branch": branch, "size": size}  # fmt: skip


class GitHub:
    """Answers the search with ``items``, a page at a time, and archive addresses with an archive."""

    def __init__(self, items, refuse=None, missing=()):
        self.items, self.refuse, self.missing = items, refuse, set(missing)
        self.asked: list[tuple[str, dict]] = []

    def __call__(self, address, headers):
        self.asked.append((address, dict(headers)))
        parsed = urllib.parse.urlparse(address)
        if parsed.netloc == "api.github.com":
            asked = urllib.parse.parse_qs(parsed.query)
            page, size = int(asked["page"][0]), int(asked["per_page"][0])
            return io.BytesIO(json.dumps({"items": self.items[(page - 1) * size : page * size]}).encode("utf-8"))
        name = "/".join(parsed.path.split("/")[1:3])
        if self.refuse and name == self.refuse:
            raise urllib.error.HTTPError(address, 429, "Too Many Requests", {}, None)
        if name in self.missing:
            raise urllib.error.HTTPError(address, 404, "Not Found", {}, None)
        return io.BytesIO(archive(name.split("/")[1]))


def quiet(_seconds):
    return None


TEN = [item(f"org/project{index}", 1000 - index, "Apache-2.0" if index % 2 else "MIT") for index in range(10)]


# ------------------------------------------------------------------ where things go


@pytest.mark.parametrize(
    "sources, held_out, folder",
    [
        (["raw"], False, "data"),
        (["raw-held-out"], False, "eval"),
        (["raw/chats.jsonl"], False, "data/chats"),
        (["raw-held-out/chats.jsonl"], False, "eval/chats"),
        (["raw/stackoverflow.com.7z"], False, "data/stackoverflow.com"),
        (["raw/stackoverflow.com.7z"], True, "eval/stackoverflow.com"),
        (["raw/gutenberg/txt-files.tar"], False, "data/gutenberg"),
        (["raw/github/sources.json"], False, "data/github"),
        (["raw-held-out/github/sources.json"], False, "eval/github"),
        (["raw/books/a.txt", "raw/books/b.txt"], False, "data/books"),
        (["raw/pages.tar.gz"], False, "data/pages"),
    ],
)
def test_converted_data_goes_to_the_folder_that_belongs_to_where_the_raw_data_is(tmp_path, sources, held_out, folder):
    assert fetch.converted_folder([Path(source) for source in sources], held_out=held_out, base=tmp_path).as_posix() == folder


def test_raw_data_kept_elsewhere_or_in_two_places_needs_a_folder_named(tmp_path):
    with pytest.raises(ValueError, match="give --out DIR, or keep raw data in raw/"):
        fetch.converted_folder([Path("downloads/chats.jsonl")], base=tmp_path)
    with pytest.raises(ValueError, match="more than one folder \\(data/a, data/b\\)"):
        fetch.converted_folder([Path("raw/a.txt"), Path("raw/b.txt")], base=tmp_path)
    with pytest.raises(ValueError, match="more than one folder"):
        fetch.converted_folder([Path("raw/a.txt"), Path("raw-held-out/a.txt")], base=tmp_path)


def test_convert_writes_to_the_folder_that_belongs_to_the_raw_data_when_none_is_named(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for folder in ("raw", "raw-held-out", "elsewhere"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "notes.txt").write_text(TEXT * 5, encoding="utf-8")
    assert main(["convert", "raw/notes.txt", "--license", "MIT"]) == 0
    assert main(["convert", "raw-held-out/notes.txt", "--license", "MIT"]) == 0
    assert (tmp_path / "data" / "notes" / "manifest.json").is_file() and (tmp_path / "eval" / "notes" / "manifest.json").is_file()
    assert "data/notes" in capsys.readouterr().out.replace("\\", "/")
    assert main(["convert", "elsewhere/notes.txt", "--license", "MIT"]) == 2
    assert "give --out DIR" in capsys.readouterr().err
    assert main(["convert", "elsewhere/notes.txt", "--license", "MIT", "--out", "anywhere"]) == 0, "a folder named is still used"


# ------------------------------------------------------------------ the search


def test_the_search_asks_for_the_most_starred_and_reads_every_page_it_needs():
    many = [item(f"org/project{index}", 5000 - index) for index in range(230)]
    github = GitHub(many + [item("org/project0", 5000)])
    found = fetch.search(150, language="python", topic="web", min_stars=50, open_url=github, sleep=quiet)
    assert [repository.name for repository in found] == [f"org/project{index}" for index in range(150)]
    assert found[0] == fetch.Repository("org/project0", 5000, "MIT", "main", 100) and found[0].file == "org__project0.tar.gz"
    asked = [urllib.parse.parse_qs(urllib.parse.urlparse(address).query) for address, _ in github.asked]
    assert [query["page"] for query in asked] == [["1"], ["2"]]
    assert asked[0]["q"] == ["stars:>=50 archived:false language:python topic:web"] and asked[0]["sort"] == ["stars"]
    headers = github.asked[0][1]
    assert headers["User-Agent"] == "llmframework" and "Authorization" not in headers, "nothing about the user is sent"
    fetch.search(1, token="example", open_url=github, sleep=quiet)
    assert github.asked[-1][1]["Authorization"] == "Bearer example"


def test_a_search_that_cannot_be_made_says_why():
    with pytest.raises(fetch.FetchError, match="from 1 to 1000"):
        fetch.search(1001, open_url=GitHub([]), sleep=quiet)
    with pytest.raises(fetch.FetchError, match="--language is a name"):
        fetch.search(5, language="python stars:<3 OR", open_url=GitHub([]), sleep=quiet)

    def limited(address, headers):
        raise urllib.error.HTTPError(address, 403, "rate limit exceeded", {}, None)

    with pytest.raises(fetch.FetchError, match="Wait a few minutes and run the same command again"):
        fetch.search(5, open_url=limited, sleep=quiet)


def test_a_repository_is_used_only_if_its_licence_can_be_named_and_allowed():
    listed = [fetch.Repository("a/mit", 9, "MIT", "main", 10), fetch.Repository("a/none", 8, None, "main", 10),
              fetch.Repository("a/gpl", 7, "GPL-3.0-only", "main", 10), fetch.Repository("a/huge", 6, "MIT", "main", 600 * 1024)]  # fmt: skip
    chosen, skipped = fetch.select(listed)
    assert [repository.name for repository in chosen] == ["a/mit", "a/gpl"]
    assert "no licence GitHub can name" in skipped["a/none"] and "more than --max-mb 500" in skipped["a/huge"]
    chosen, skipped = fetch.select(listed, licenses=["mit", "Apache-2.0"])
    assert [repository.name for repository in chosen] == ["a/mit"] and "GPL-3.0-only, which --license does not list" in skipped["a/gpl"]
    found = fetch.search(3, open_url=GitHub([item("a/x", 3, "NOASSERTION"), item("a/y", 2, None), item("../z", 1), item("a/..", 1),
                                               item("a/b/c", 1)]), sleep=quiet)  # fmt: skip
    assert [(repository.name, repository.license) for repository in found] == [("a/x", None), ("a/y", None)]


# ------------------------------------------------------------------ the download


def test_repositories_are_downloaded_into_the_raw_folders_with_their_licences(tmp_path):
    github = GitHub(TEN + [item("org/unlicensed", 1, None)])
    said = []
    report = fetch.fetch_github(11, base=tmp_path, open_url=github, sleep=quiet, say=said.append)
    assert report.listed == 11 and len(report.fetched) == 10 and report.held_out == ["org/project9"]
    assert "no licence" in report.skipped["org/unlicensed"] and len(said) == 10
    raw, aside = tmp_path / "raw" / "github", tmp_path / "raw-held-out" / "github"
    assert sorted(file.name for file in raw.iterdir()) == sorted([f"org__project{index}.tar.gz" for index in range(9)]
                                                                   + ["repositories.json", "sources.json"])  # fmt: skip
    assert sorted(file.name for file in aside.iterdir()) == ["org__project9.tar.gz", "repositories.json", "sources.json"]
    sources = json.loads((raw / "sources.json").read_text(encoding="utf-8"))
    assert sources[0] == {"path": "org__project0.tar.gz", "license": "MIT", "format": "docs"}
    assert sources[1]["license"] == "Apache-2.0" and len(sources) == 9
    listing = json.loads((raw / "repositories.json").read_text(encoding="utf-8"))
    first = listing[0]
    assert first["name"] == "org/project0" and first["url"] == "https://github.com/org/project0" and first["stars"] == 1000
    held = (raw / "org__project0.tar.gz").read_bytes()
    assert first["bytes"] == len(held) == report.bytes // 10 or first["bytes"] == len(held)
    import hashlib

    assert first["sha256"] == hashlib.sha256(held).hexdigest()
    downloads = [address for address, _ in github.asked if "api.github.com" not in address]
    assert downloads[0] == "https://github.com/org/project0/archive/refs/heads/main.tar.gz"
    assert all("Authorization" not in headers for address, headers in github.asked if "api.github.com" not in address)


def test_a_run_that_is_stopped_is_continued_by_the_same_command(tmp_path):
    report = fetch.fetch_github(10, base=tmp_path, open_url=GitHub(TEN, refuse="org/project4"), sleep=quiet)
    assert report.fetched == [f"org/project{index}" for index in range(4)] and "Wait a few minutes" in report.stopped
    raw = tmp_path / "raw" / "github"
    assert len(json.loads((raw / "sources.json").read_text(encoding="utf-8"))) == 4, "what was fetched is already usable"
    assert not list(raw.glob("*.part"))
    github = GitHub(TEN, missing=["org/project7"])
    report = fetch.fetch_github(10, base=tmp_path, open_url=github, sleep=quiet)
    assert report.kept == [f"org/project{index}" for index in range(4)] and report.stopped is None
    assert report.fetched == ["org/project4", "org/project5", "org/project6", "org/project8", "org/project9"]
    assert "404" in report.skipped["org/project7"]
    assert len([address for address, _ in github.asked if "/archive/" in address]) == 6, "nothing is downloaded twice"
    assert len(json.loads((raw / "sources.json").read_text(encoding="utf-8"))) == 8


def test_an_archive_larger_than_allowed_is_not_kept(tmp_path):
    report = fetch.fetch_github(1, base=tmp_path, open_url=GitHub([item("org/big", 5)]), sleep=quiet, max_mb=1)
    assert report.fetched == ["org/big"]

    def endless(address, headers):
        return GitHub([item("org/big", 5)])(address, headers) if "api.github.com" in address else io.BytesIO(b"x" * (2 << 20))

    report = fetch.fetch_github(1, base=tmp_path / "other", open_url=endless, sleep=quiet, max_mb=1)
    assert report.fetched == [] and report.skipped == {"org/big": "larger than --max-mb"}
    assert not list((tmp_path / "other").rglob("*.tar.gz*"))


# ------------------------------------------------------------------ the commands, end to end


def test_fetch_then_convert_makes_training_and_held_out_data_from_repositories(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(fetch, "_open", GitHub(TEN + [item("org/unlicensed", 1, None)]))
    monkeypatch.setattr(fetch.time, "sleep", quiet)

    assert main(["fetch", "github", "--top", "11", "--list"]) == 0
    listed = capsys.readouterr().out
    assert "org/unlicensed   (no licence GitHub can name" in listed and "org/project9   (held out)" in listed
    assert "10 of 11 would be downloaded, 1 of them held out. Nothing was downloaded." in listed and not (tmp_path / "raw").exists()

    assert main(["fetch", "github", "--top", "11", "--language", "python"]) == 0
    said = capsys.readouterr().out
    assert "Downloaded 10 repositories" in said and "They are in raw/github, and 1 kept aside" in said
    assert "Licences (a recipe's data.licenses lists the ones you accept): MIT 5, Apache-2.0 5" in said
    assert "python -m llmframework convert --sources raw/github/sources.json" in said
    assert "python -m llmframework convert --sources raw-held-out/github/sources.json" in said

    assert main(["convert", "--sources", "raw/github/sources.json"]) == 0
    assert main(["convert", "--sources", "raw-held-out/github/sources.json"]) == 0
    capsys.readouterr()
    training = load_manifest(tmp_path / "data" / "github" / "manifest.json")
    assert {shard.license for shard in training.shards} == {"MIT", "Apache-2.0"} and sum(shard.records for shard in training.shards) == 18
    held = load_manifest(tmp_path / "eval" / "github" / "manifest.json")
    assert sum(shard.records for shard in held.shards) == 2, "the README and the guide of the one repository kept aside"
    lines = [json.loads(line) for shard in (tmp_path / "data" / "github" / "shards").glob("*.jsonl")
             for line in shard.read_text(encoding="utf-8").splitlines()]  # fmt: skip
    assert all("not documentation" not in line["text"] for line in lines), "no source code"

    assert main(["fetch", "github", "--top", "11", "--license", "MIT,Apache-2.0"]) == 0
    assert "Downloaded 0 repositories (0.0 MB); 10 were already there" in capsys.readouterr().out
    assert main(["fetch", "github", "--top", "5000"]) == 2 and "from 1 to 1000" in capsys.readouterr().err
