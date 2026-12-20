"""The vertical slice end to end: raw files → shards → recipe → data order → promotion (SPEC §2)."""

import json

import pytest
from conftest import TOKENIZER

from llmframework.dataloader import DeterministicLoader
from llmframework.errors import TamperError
from llmframework.gates import EvalReport, Gate, evaluate_promotion
from llmframework.guardrails import Action, StabilityMonitor, StabilityPolicy
from llmframework.ingest import RecordStore, Source, convert
from llmframework.manifest import load_manifest, verify_manifest
from llmframework.recipe import TokenizerInfo, parse_recipe, preflight


@pytest.fixture
def ingested(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [{"text": f"open example {n}"} for n in range(6)]
    (raw / "open.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (raw / "noncommercial.txt").write_text("not for commercial training", encoding="utf-8")
    (raw / "unlicensed.txt").write_text("nobody knows where this came from", encoding="utf-8")
    sources = [
        Source(raw / "open.jsonl", license="Apache-2.0"),
        Source(raw / "noncommercial.txt", license="CC-BY-NC-4.0"),
        Source(raw / "unlicensed.txt"),
    ]
    out = tmp_path / "data"
    return convert(sources, out), out


def test_raw_files_to_a_promotion_decision(ingested, scratch_doc):
    report, out = ingested
    assert report.records == 8 and not report.rejections

    # The manifest written to disk is the one a recipe pins, and it still matches the shards.
    manifest = load_manifest(out / "manifest.json")
    assert manifest.id == report.manifest.id
    verify_manifest(manifest, out)

    scratch_doc["data"] = {"manifest": manifest.id, "licenses": ["Apache-2.0"]}
    recipe = parse_recipe(scratch_doc)
    preflight(recipe, tokenizer=TokenizerInfo(TOKENIZER, 32000))

    # Only the licensed, unquarantined shard is ever read, and every address resolves to a record.
    loader = DeterministicLoader(manifest, seed=recipe.init["seed"], batch_size=2, policy=recipe.license_policy)
    store = RecordStore(manifest, out)
    epoch = [store.get(address) for step in range(loader.steps_per_epoch) for address in loader.batch(step)]
    assert sorted(record["text"] for record in epoch) == [f"open example {n}" for n in range(6)]
    assert {record["source"]["license"] for record in epoch} == {"Apache-2.0"}

    # A stand-in for training: the recipe's abort policy drives the guardrail.
    monitor = StabilityMonitor(StabilityPolicy(loss_spike_factor=recipe.doc["abort"]["loss_spike_factor"]))
    assert all(monitor.observe(step, 3.0 - 0.1 * step) is Action.CONTINUE for step in range(10))

    gates = [Gate("accuracy", floor=0.5, max_regression=0.01)]
    first = evaluate_promotion(EvalReport({"accuracy": 0.61}), None, gates, bootstrap=True)
    worse = evaluate_promotion(EvalReport({"accuracy": 0.55}), EvalReport({"accuracy": 0.61}), gates)
    assert first.promoted and not worse.promoted


def test_a_shard_edited_after_ingestion_stops_the_pipeline(ingested):
    """M2 on real ingested data."""
    report, out = ingested
    shard = out / report.manifest.shards[0].path
    shard.write_bytes(shard.read_bytes().replace(b"open example 0", b"poisoned text 0"))
    with pytest.raises(TamperError) as caught:
        verify_manifest(load_manifest(out / "manifest.json"), out)
    assert "shard_modified" in caught.value.codes


def test_a_manifest_edited_by_hand_is_rejected_on_load(ingested):
    """M4: lifting a quarantine by editing the file changes the content, not the stored id."""
    _, out = ingested
    path = out / "manifest.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    for shard in document["shards"]:
        shard["quarantine"] = None
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(TamperError) as caught:
        load_manifest(path)
    assert "manifest_modified" in caught.value.codes
