"""Token census: how many training tokens a manifest holds for a given tokenizer.

Spec: ``docs/SPEC.md`` §4.1 (invariants T1–T4).

The estimator's cost is proportional to the number of training tokens, and that number
depends on the tokenizer, not only on the data. So a census is kept *beside* the manifest,
keyed by the manifest id and the tokenizer's hash: the manifest id must not change because
somebody counted its tokens.

The tokenizer is a plug-in: any function from text to a token count. The core imports no
tokenizer library. Without one, the count is approximated from the size of the text and is
labelled as an approximation wherever it is used.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from llmframework.errors import ManifestError, TamperError
from llmframework.manifest import LicensePolicy, Manifest, canonical_json, select_shards

SPEC_VERSION = 1
# The rule of thumb for English text and byte-pair tokenizers. Other languages, code and
# other tokenizers differ, sometimes by a factor of two: this is a planning figure only.
BYTES_PER_TOKEN = 4.0


@dataclass(frozen=True)
class TokenCensus:
    manifest_id: str
    tokenizer_sha256: str | None  # None: no tokenizer was used, the count is approximate
    tokens: Mapping[str, int]  # shard sha256 → tokens; quarantined shards are not counted

    @property
    def exact(self) -> bool:
        return self.tokenizer_sha256 is not None

    @property
    def id(self) -> str:
        return hashlib.sha256(canonical_json(self._body()).encode("utf-8")).hexdigest()

    def _body(self) -> dict[str, Any]:
        return {
            "spec": SPEC_VERSION,
            "manifest_id": self.manifest_id,
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokens": dict(sorted(self.tokens.items())),
        }

    def total(self, manifest: Manifest, policy: LicensePolicy | None = None) -> int:
        """Tokens in the shards a recipe with this licence policy would train on (T2).

        Raises ``ManifestError(codes=["census_mismatch"])`` if the census was made for a
        different manifest (T3).
        """
        if manifest.id != self.manifest_id:
            raise ManifestError(
                f"this census counts manifest {self.manifest_id[:12]}…, not {manifest.id[:12]}…",
                codes=["census_mismatch"],
            )
        return sum(self.tokens[shard.sha256] for shard in select_shards(manifest, policy).included)

    @property
    def assumption(self) -> str:
        """How the count was made, in words, for the list of assumptions shown with an estimate (T4)."""
        if self.exact:
            return f"training tokens counted with tokenizer {self.tokenizer_sha256[:12]}…"
        return (
            f"training tokens are approximate: UTF-8 bytes of text ÷ {BYTES_PER_TOKEN:g}, with no tokenizer; "
            f"the real count can differ by a factor of two"
        )


def _content(record: Mapping[str, Any]) -> str:
    if "text" in record:
        return record["text"]
    return "\n".join(message["content"] for message in record.get("messages", ()))


def count_tokens(
    manifest: Manifest,
    root: Path,
    count: Callable[[str], int] | None = None,
    tokenizer_sha256: str | None = None,
) -> TokenCensus:
    """Count the tokens of every shard that could be trained on.

    ``count`` maps a record's text to its number of tokens and must come with the hash of
    the tokenizer it uses. Without ``count`` the result is an approximation (T1).
    Quarantined shards are skipped: they are never trained on, and may not be safe to read.
    """
    if (count is None) != (tokenizer_sha256 is None):
        raise ValueError("give both a tokenizer function and its hash, or neither")
    measure = count or (lambda text: math.ceil(len(text.encode("utf-8")) / BYTES_PER_TOKEN))
    tokens: dict[str, int] = {}
    for shard in manifest.shards:
        if not shard.loadable:
            continue
        total = 0
        with open(Path(root) / shard.path, "rb") as lines:
            for line in lines:
                if line.strip():
                    total += int(measure(_content(json.loads(line))))
        tokens[shard.sha256] = total
    return TokenCensus(manifest.id, tokenizer_sha256, tokens)


def census_path(directory: Path, census: TokenCensus) -> Path:
    """Where a census is kept beside its manifest: one file per tokenizer."""
    name = census.tokenizer_sha256[:16] if census.exact else "approximate"
    return Path(directory) / f"census-{name}.json"


def save_census(census: TokenCensus, path: Path) -> None:
    document = {"id": census.id, **census._body()}
    Path(path).write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_census(path: Path) -> TokenCensus:
    """Raises ``TamperError(codes=["census_modified"])`` if the content does not match its id."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        census = TokenCensus(document["manifest_id"], document["tokenizer_sha256"], dict(document["tokens"]))
        stored, spec = document["id"], document["spec"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ManifestError(f"{path}: not a readable census ({error})", codes=["census_malformed"]) from error
    if spec != SPEC_VERSION:
        raise ManifestError(f"{path}: unsupported census spec {spec!r}", codes=["unsupported_spec"])
    if census.id != stored:
        raise TamperError(f"{path}: content does not match its recorded id", codes=["census_modified"])
    return census
