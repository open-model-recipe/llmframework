"""The command line: ``llmframework <command>`` or ``python -m llmframework <command>``.

``convert``   raw files → shards and a manifest. Prints the manifest id a recipe pins.
``describe``  a checkpoint directory or a tokenizer → the values a recipe pins for it.
``train``     a recipe and its data → a trained model, stage by stage.

Estimating is still done from Python (see the README).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from llmframework.backends.base import stage_method
from llmframework.errors import RecipeError
from llmframework.ingest import FORMATS, IngestReport, Source, convert
from llmframework.manifest import load_manifest
from llmframework.recipe import Recipe, parse_recipe
from llmframework.record import read_record
from llmframework.run import Dataset, RecipeResult, run_recipe

SOURCE_FIELDS = frozenset({"path", "license", "format", "mapping"})
BACKENDS = ("auto", "llamafactory", "reference")
BACKEND_TITLES = {"llamafactory": "LLaMA-Factory", "reference": "the reference backend"}
# How many rejections are listed one by one; the rest are counted by reason.
LISTED = 20


def _mapping(pairs: Sequence[str]) -> dict[str, str] | None:
    mapping = {}
    for pair in pairs:
        name, separator, field = pair.partition("=")
        if not separator or not name or not field:
            raise ValueError(f"--map takes NAME=FIELD (for example text=description), not {pair!r}")
        mapping[name] = field
    return mapping or None


def _listed_sources(path: Path) -> list[Source]:
    """The sources named in a JSON file: a list of ``{"path", "license", "format", "mapping"}``.
    A relative path is relative to the folder the file is in."""
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read the sources file {path}: {error}") from None
    if not isinstance(entries, list) or not all(isinstance(entry, dict) and "path" in entry for entry in entries):
        raise ValueError(f'{path} must hold a list of sources, each like {{"path": "...", "license": "..."}}')
    sources = []
    for entry in entries:
        unknown = sorted(entry.keys() - SOURCE_FIELDS)
        if unknown:
            raise ValueError(f"{path}: a source has no field {unknown[0]!r} (it has: {', '.join(sorted(SOURCE_FIELDS))})")
        sources.append(Source((path.parent / entry["path"]), entry.get("license"), entry.get("mapping"), entry.get("format")))
    return sources


def _convert(args: argparse.Namespace) -> int:
    sources = [Source(Path(path), args.license, _mapping(args.map), args.format) for path in args.paths]
    if args.sources:
        if args.license or args.format or args.map:
            raise ValueError("--license, --format and --map apply to the paths on the command line; "
                             "in a sources file each source carries its own")  # fmt: skip
        sources += _listed_sources(Path(args.sources))
    if not sources:
        raise ValueError("nothing to convert: name files or folders, or give --sources")
    missing = [str(source.path) for source in sources if not source.path.exists()]
    if missing:
        raise ValueError(f"no such file or folder: {', '.join(missing)}")
    report = convert(sources, Path(args.out), root=None if args.root is None else Path(args.root))
    print(json.dumps(_as_json(report, args.out), indent=2) if args.json else _as_text(report, args.out))
    return 0 if report.records else 1


def _as_json(report: IngestReport, out: str) -> dict[str, Any]:
    return {
        "out": str(Path(out)),
        "manifest": str(Path(out) / "manifest.json"),
        "manifest_id": report.manifest.id,
        "files": report.discovered,
        "files_converted": report.converted,
        "records": report.records,
        "shards": [{"path": shard.path, "records": shard.records, "license": shard.license,
                    "quarantine": shard.quarantine} for shard in report.manifest.shards],  # fmt: skip
        "rejections": [{"source": r.source, "locator": r.locator, "reason": r.reason} for r in report.rejections],
    }


def _as_text(report: IngestReport, out: str) -> str:
    lines = [f"Converted {report.converted} of {report.discovered} files into {report.records} records."]
    if not report.records:
        lines.append("Nothing was written that can be trained on.")
    lines += [
        f"Wrote {Path(out) / 'manifest.json'} and {len(report.manifest.shards)} shard(s) under {Path(out) / 'shards'}.",
        "",
        "Manifest id (a recipe pins it as data.manifest, in quotes):",
        f"  {report.manifest.id}",
        "",
        "Shards:",
    ]
    for shard in report.manifest.shards:
        held = f"   QUARANTINED ({shard.quarantine}): never trained on" if shard.quarantine else ""
        lines.append(f"  {shard.path}   {shard.records} records   {shard.license}{held}")
    if any(shard.quarantine == "unknown_license" for shard in report.manifest.shards):
        lines.append("  Files given no licence are kept apart and not trained on. Name their licence with --license.")
    if report.rejections:
        counts = Counter(rejection.reason for rejection in report.rejections)
        lines += ["", f"Rejected ({len(report.rejections)}): " + ", ".join(f"{n} {reason}" for reason, n in sorted(counts.items()))]
        for rejection in report.rejections[:LISTED]:
            where = f" ({rejection.locator})" if rejection.locator else ""
            lines.append(f"  {rejection.reason}   {rejection.source}{where}")
        if len(report.rejections) > LISTED:
            lines.append(f"  ... and {len(report.rejections) - LISTED} more; --json lists them all")
    return "\n".join(lines)


def _describe(args: argparse.Namespace) -> int:
    from llmframework.backends.reference import describe_directory, describe_tokenizer_file

    path = Path(args.path)
    if not path.exists():
        raise ValueError(f"no such file or folder: {path}")
    if path.is_dir() and (path / "config.json").is_file():
        info = describe_directory(path, args.name or path.name)
        print(
            f"# A checkpoint: {info.family}, vocabulary {info.vocab_size}, {info.max_positions} positions, "
            f"licence {info.license}.\n"
            f"# A recipe that adapts it starts with the lines below. Tell `train` where the model is with:\n"
            f"#   --checkpoint {info.id}={path.as_posix()}\n"
            f"init:\n"
            f"  mode: base\n"
            f"  checkpoint: {info.id}\n"
            f"  revision: \"{info.revision}\"\n"
            f"  tokenizer_sha256: \"{info.tokenizer_sha256}\"\n"
            f"  architecture_sha256: \"{info.architecture_sha256}\"   # optional"
        )
    else:
        info = describe_tokenizer_file(path)
        print(
            f"# A tokenizer. A recipe that trains from scratch starts with the lines below (add a seed, a\n"
            f"# schedule and the rest of the blueprint). Tell `train` where the tokenizer is with:\n"
            f"#   --tokenizer {path.as_posix()}\n"
            f"init:\n"
            f"  mode: scratch\n"
            f"  tokenizer_sha256: \"{info.sha256}\"\n"
            f"  blueprint:\n"
            f"    vocab_size: {info.vocab_size}"
        )
    return 0


def _recipe_file(path: Path) -> Recipe:
    """A recipe from a YAML file, or a JSON one (``.json``)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"cannot read the recipe {path}: {error}") from None
    if path.suffix.lower() == ".json":
        try:
            document = json.loads(text)
        except ValueError as error:
            raise ValueError(f"{path} is not valid JSON: {error}") from None
    else:
        try:
            import yaml
        except ImportError:
            raise ValueError("reading a YAML recipe needs PyYAML (pip install pyyaml); a .json recipe needs nothing") from None
        try:
            document = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise ValueError(f"{path} is not valid YAML: {error}") from None
    if not isinstance(document, dict):
        raise ValueError(f"{path} does not hold a recipe")
    return parse_recipe(document)


def _datasets(data: Sequence[str], held_out: Sequence[str]) -> list[Dataset]:
    """Each ``--data`` folder with the ``--eval`` folder given in the same position."""
    if held_out and len(held_out) != len(data):
        raise ValueError(f"{len(data)} --data folder(s) but {len(held_out)} --eval folder(s): give one --eval for each "
                         f"--data, in the same order")  # fmt: skip
    datasets = []
    for index, folder in enumerate(data):
        pair = [Path(folder)] + ([Path(held_out[index])] if held_out else [])
        for each in pair:
            if not (each / "manifest.json").is_file():
                raise ValueError(f"{each} holds no manifest.json: it should be a folder written by `llmframework convert`")
        manifests = [load_manifest(each / "manifest.json") for each in pair]
        datasets.append(Dataset(manifests[0], pair[0], *([manifests[1], pair[1]] if held_out else [])))
    return datasets


def choose_backend(recipe: Recipe, stage_name: str, family: str | None, capabilities: dict[str, frozenset[str]],
                   gpu: bool = True) -> str:  # fmt: skip
    """The backend that runs a stage when the user names none.

    With a GPU: LLaMA-Factory where it can (it is the one built for real-size models), and
    the reference backend for what LLaMA-Factory cannot do: building a model from a
    blueprint, and mixture-of-experts models. Without a GPU the run is a small one: the
    reference backend where it can, LLaMA-Factory for the rest. ``family`` is the
    checkpoint's, for a ``base`` recipe. A stage neither can run goes to LLaMA-Factory,
    whose refusal says what is missing."""
    stage = recipe.stage(stage_name)
    transforms = [transform.get("kind") for transform in recipe.init.get("transforms") or ()]
    if recipe.mode == "scratch":
        family = recipe.init["blueprint"]["family"]
    elif "moe_upcycle" in transforms:
        family = "moe"
    needs = {recipe.mode, family or "dense", stage_method(recipe, stage), stage.get("kind"), *transforms}
    from_blueprint = recipe.mode == "scratch" and recipe.start_of(stage_name) is None
    able = {
        "llamafactory": needs <= capabilities["llamafactory"] and not from_blueprint,
        "reference": needs <= capabilities["reference"],
    }
    for name in ("llamafactory", "reference") if gpu else ("reference", "llamafactory"):
        if able[name]:
            return name
    return "reference" if from_blueprint else "llamafactory"


def precision_problem(recipe: Recipe, chosen: dict[str, str], gpu: bool) -> str | None:
    """LLaMA-Factory trains in bf16 unless told otherwise, which needs a GPU. Said here,
    before anything runs, in place of the engine's own error part-way in."""
    if gpu:
        return None
    for stage in recipe.stages:
        precision = (stage.get("params") or {}).get("precision", "bf16")
        if chosen[stage["name"]] == "llamafactory" and precision != "fp32":
            return (f"stage {stage['name']} runs on LLaMA-Factory in {precision}, which needs a GPU, and PyTorch "
                    f"found none here. To train on the CPU, add `precision: fp32` to the stage's params")  # fmt: skip
    return None


def _has_gpu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _train(args: argparse.Namespace) -> int:
    from llmframework.backends.llamafactory import LlamaFactoryBackend
    from llmframework.backends.reference import ReferenceBackend

    recipe = _recipe_file(Path(args.recipe))
    datasets = _datasets(args.data, args.eval)
    checkpoints = {}
    for pair in args.checkpoint:
        name, separator, folder = pair.partition("=")
        if not separator or not name or not folder:
            raise ValueError(f"--checkpoint takes NAME=FOLDER (the name the recipe uses, then where it is), not {pair!r}")
        if not Path(folder).is_dir():
            raise ValueError(f"no such folder: {folder}")
        checkpoints[name] = Path(folder)
    tokenizer = None if args.tokenizer is None else Path(args.tokenizer)
    made = {
        "reference": ReferenceBackend(tokenizer=tokenizer, checkpoints=checkpoints, device=args.device),
        "llamafactory": LlamaFactoryBackend(tokenizer=tokenizer, checkpoints=checkpoints),
    }
    gpu = _has_gpu() and args.device != "cpu"
    if args.backend == "auto":
        family = None
        if recipe.mode == "base":
            family = made["reference"].describe_checkpoint(recipe.init["checkpoint"], recipe.init["revision"]).family
        capabilities = {name: backend.capabilities() for name, backend in made.items()}
        chosen = {stage["name"]: choose_backend(recipe, stage["name"], family, capabilities, gpu) for stage in recipe.stages}
    else:
        chosen = {stage["name"]: args.backend for stage in recipe.stages}
    trouble = precision_problem(recipe, chosen, gpu)
    if trouble:
        raise ValueError(trouble)

    print(f"Recipe {recipe.name}: {len(recipe.stages)} stage(s), written to {Path(args.out)}")
    first = "the recipe's checkpoint" if recipe.mode == "base" else "the recipe's blueprint"
    for stage in recipe.stages:
        start = recipe.start_of(stage["name"]) or first
        print(f"  {stage['name']}: {stage['kind']}, {stage_method(recipe, stage)}, on "
              f"{BACKEND_TITLES[chosen[stage['name']]]}, starting from {start}")  # fmt: skip
    if not args.eval:
        print("  No --eval given: nothing can be promoted without a held-out set to judge it on.")
    sys.stdout.flush()
    result = run_recipe(recipe, backend={name: made[which] for name, which in chosen.items()}, out_dir=Path(args.out),
                        datasets=datasets, resume=args.resume)  # fmt: skip
    print(_result_text(recipe, result))
    return 0 if result.complete else 1


def _result_text(recipe: Recipe, result: RecipeResult) -> str:
    lines = [""]
    for stage in result.stages:
        line = f"{stage.stage}: {stage.status} after {stage.steps} steps, {stage.rollbacks} rollback(s), {stage.gpu_hours:.2f} device-hours"
        if stage.reason:
            line += f" ({stage.reason})"
        lines.append(line)
        gate = next((entry for entry in read_record(stage.record) if entry.get("kind") == "gate"), None)
        if gate:
            before, after = gate.get("baseline") or {}, gate.get("candidate") or {}
            for metric in sorted(after.keys() & before.keys() - {"eval_tokens", "eval_records"}):
                lines.append(f"  {metric}: {before[metric]:.4g} at the start, {after[metric]:.4g} now")
        if stage.decision is not None and not stage.decision.promoted:
            lines.append("  not promoted: " + ", ".join(f"{failure.metric} ({failure.reason})" for failure in stage.decision.failures))
    waiting = [stage["name"] for stage in recipe.stages][len(result.stages):]
    if waiting:
        lines.append(f"not run: {', '.join(waiting)} (the recipe stops at the first stage that is not promoted)")
    lines.append("")
    if result.complete:
        lines.append(f"Done. The model is in {result.checkpoint}")
    else:
        lines.append(f"The recipe did not finish: the last stage to run was {result.status}. "
                     f"Each stage's record.jsonl says what happened.")  # fmt: skip
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="llmframework", description="Produce language models from pinned data and recipes.")
    commands = top.add_subparsers(dest="command", required=True, metavar="COMMAND")

    one = commands.add_parser(
        "convert",
        help="turn raw files into training shards and a manifest",
        description="Turn raw files (text, Markdown, HTML, XML, DOCX, PDF, JSON, JSONL, CSV, TSV, Excel) into "
                    "training shards and a manifest. The raw files can be anywhere and are not changed; "
                    "--out is a new folder that receives manifest.json and shards/.",
        epilog='Example:  llmframework convert raw/wiki raw/handbook.pdf --license CC-BY-4.0 --out data\n'
               'Sources with different licences or layouts go in a JSON file given with --sources:\n'
               '  [{"path": "wiki", "license": "CC-BY-SA-4.0"},\n'
               '   {"path": "chats.json", "license": "MIT", "format": "sharegpt"},\n'
               '   {"path": "tickets.csv", "license": "Apache-2.0", "mapping": {"text": "description"}}]',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    one.add_argument("paths", nargs="*", metavar="PATH", help="a raw file, or a folder (every file under it)")
    one.add_argument("--out", required=True, metavar="DIR", help="the folder to write to; it must not already hold shards")
    one.add_argument("--license", metavar="ID", help="the licence of these files, as an SPDX identifier such as "
                     "Apache-2.0 or CC-BY-4.0 (or LicenseRef-<name>). Without it they are quarantined")  # fmt: skip
    one.add_argument("--format", choices=FORMATS, help="the layout of JSON and JSONL records written for another tool")
    one.add_argument("--map", action="append", default=[], metavar="NAME=FIELD",
                     help="where a field is in the files, e.g. text=description; repeat for more")  # fmt: skip
    one.add_argument("--sources", metavar="FILE", help="a JSON file listing sources, each with its own licence, format and mapping")
    one.add_argument("--root", metavar="DIR", help="the folder source paths are recorded relative to "
                     "(default: the deepest folder that contains every input)")  # fmt: skip
    one.add_argument("--json", action="store_true", help="print the result as JSON")
    one.set_defaults(run=_convert)

    two = commands.add_parser(
        "describe",
        help="print what a recipe pins for a checkpoint or a tokenizer",
        description="Print the values a recipe pins: for a checkpoint directory (transformers layout) its "
                    "revision, tokenizer hash and architecture hash; for a tokenizer.json its hash and size.",
    )  # fmt: skip
    two.add_argument("path", metavar="PATH", help="a checkpoint directory, or a tokenizer.json (or its folder)")
    two.add_argument("--name", help="the name recipes will use for the checkpoint (default: the folder's name)")
    two.set_defaults(run=_describe)

    three = commands.add_parser(
        "train",
        help="train the model a recipe describes",
        description="Run every stage of a recipe: check it, train, judge the result on the held-out set, and "
                    "export the model if it passes. Nothing is trained until the recipe, the data, the "
                    "checkpoint and the tokenizer have been checked against each other.",
        epilog="Example:  llmframework train recipe.yaml --data data --eval eval --out runs/my-model "
               "--checkpoint my-org/base-model=checkpoints/base-model",
    )  # fmt: skip
    three.add_argument("recipe", metavar="RECIPE", help="the recipe: a YAML file, or JSON if it ends in .json")
    three.add_argument("--data", action="append", required=True, metavar="DIR",
                       help="a folder written by `convert`. Repeat it when stages pin different data")  # fmt: skip
    three.add_argument("--eval", action="append", default=[], metavar="DIR",
                       help="the held-out folder for each --data, in the same order. Without it nothing is promoted")  # fmt: skip
    three.add_argument("--out", required=True, metavar="DIR", help="where the run is written: one folder per stage")
    three.add_argument("--checkpoint", action="append", default=[], metavar="NAME=DIR",
                       help="where the checkpoint the recipe names is, e.g. my-org/base-model=checkpoints/base-model")  # fmt: skip
    three.add_argument("--tokenizer", metavar="FILE", help="a tokenizer.json: needed to train from scratch")
    three.add_argument("--backend", choices=BACKENDS, default="auto",
                       help="what trains each stage. auto (default): with a GPU, LLaMA-Factory where it can and the "
                            "reference backend for training from scratch and for mixture-of-experts models; "
                            "without a GPU, the reference backend where it can")  # fmt: skip
    three.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                       help="auto (default) uses a GPU if PyTorch can; cpu trains without one")  # fmt: skip
    three.add_argument("--resume", action="store_true", help="continue a run that was interrupted, in the same --out")
    three.set_defaults(run=_train)
    return top


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command. Returns the exit status: 0 done, 1 nothing produced, 2 it could not be done."""
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except (RecipeError, ValueError) as error:
        codes = getattr(error, "codes", ())
        said = str(error).replace("pass resume=True", "add --resume")  # the run loop speaks to Python callers
        print(f"error: {said}" + (f" [{', '.join(codes)}]" if codes else ""), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nstopped. Run the same command with --resume to continue from the last checkpoint.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
