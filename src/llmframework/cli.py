"""The command line: ``llmframework <command>`` or ``python -m llmframework <command>``.

``convert``   raw files → shards and a manifest. Prints the manifest id a recipe pins.
``describe``  a checkpoint directory or a tokenizer → the values a recipe pins for it.
``train``     a recipe and its data → a trained model, stage by stage.
``fetch``     published raw data (the most-starred GitHub repositories) → the raw folders.

Estimating is still done from Python (see the README).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from llmframework.backends.base import stage_method
from llmframework.errors import RecipeError
from llmframework.census import BYTES_PER_TOKEN
from llmframework import corpora, fetch
from llmframework.ingest import CORPORA, DEFAULT_MAX_CHARS, FORMATS, IngestReport, Source, convert, record_text
from llmframework.manifest import load_manifest
from llmframework.recipe import ROUTED_TRANSFORMS, Recipe, parse_recipe
from llmframework.record import read_record
from llmframework.run import Dataset, RecipeResult, run_recipe

SOURCE_FIELDS = frozenset({"path", "license", "format", "mapping", "options"})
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


def _options(pairs: Sequence[str]) -> dict[str, str] | None:
    options = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name:
            raise ValueError(f"--set takes NAME=VALUE (for example min_score=5), not {pair!r}")
        options[name.strip().replace("-", "_")] = value
    return options or None


def _listed_sources(path: Path) -> list[Source]:
    """The sources named in a JSON file: a list of ``{"path", "license", "format", "mapping", "options"}``.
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
        options = entry.get("options")
        if options is not None and not isinstance(options, dict):
            raise ValueError(f'{path}: options is a set of names and values, like {{"min_score": 5}}')
        if options and isinstance(options.get("catalog"), str):  # a file named there is beside the sources file
            options = {**options, "catalog": str(path.parent / options["catalog"])}
        sources.append(Source((path.parent / entry["path"]), entry.get("license"), entry.get("mapping"), entry.get("format"), options))
    return sources


def _convert(args: argparse.Namespace) -> int:
    options = _options(args.set)
    if options and args.format not in CORPORA:
        raise ValueError(f"--set gives an option to a collection's converter: add --format {' or --format '.join(CORPORA)}")
    sources = [Source(Path(path), args.license, _mapping(args.map), args.format, options) for path in args.paths]
    if args.sources:
        if args.license or args.format or args.map or args.set:
            raise ValueError("--license, --format, --map and --set apply to the paths on the command line; "
                             "in a sources file each source carries its own")  # fmt: skip
        sources += _listed_sources(Path(args.sources))
    if not sources and not args.finish:
        raise ValueError("nothing to convert: name files or folders, or give --sources")
    missing = [str(source.path) for source in sources if not source.path.exists()]
    if missing:
        raise ValueError(f"no such file or folder: {', '.join(missing)}")
    if args.max_chars < 0:
        raise ValueError("--max-chars is a number of characters; 0 never splits")
    out = args.out
    if out is None and args.finish and not sources:
        raise ValueError("--finish needs the folder whose conversion to finish: give --out DIR, or the command as it was typed")
    if out is None:  # the folder that belongs to where the raw data is: raw/x -> data/x, raw-held-out/x -> eval/x
        named = [Path(path) for path in args.paths] + ([Path(args.sources)] if args.sources else [])
        out = fetch.converted_folder(named, held_out=(options or {}).get("part") == "held_out").as_posix()
    if args.finish:  # the shards are there and the manifest is not: nothing is converted
        from llmframework.ingest import finish

        manifest = finish(Path(out), sources, root=None if args.root is None else Path(args.root), max_chars=args.max_chars)
        records = sum(shard.records for shard in manifest.shards)
        print(f"Finished the conversion in {Path(out).as_posix()}: {records} records in {len(manifest.shards)} shard(s). "
              f"Nothing was converted again.\n  manifest: {manifest.id}")  # fmt: skip
        return 0 if records else 1
    corpora.progress = None if args.json else lambda text: print(text, file=sys.stderr, flush=True)
    try:
        report = convert(sources, Path(out), root=None if args.root is None else Path(args.root), max_chars=args.max_chars)
    finally:
        corpora.progress = None
    print(json.dumps(_as_json(report, out), indent=2) if args.json else _as_text(report, out))
    return 0 if report.records else 1


def _megabytes(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"


def _fetch(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None  # used for GitHub's search only; never written
    licenses = [name for given in args.license for name in given.split(",") if name.strip()] or None
    wanted = dict(language=args.language, topic=args.topic, min_stars=args.min_stars)
    if args.list:
        listed = fetch.search(args.top, token=token, **wanted)
        chosen, skipped = fetch.select(listed, licenses=licenses, max_mb=args.max_mb)
        aside = fetch.held_out(chosen, args.held_out_every)
        for repository in listed:
            note = skipped.get(repository.name) or ("held out" if repository.name in aside else "")
            print(f"{repository.stars:>8}  {repository.license or '-':<18} {repository.name}" + (f"   ({note})" if note else ""))
        print(f"\n{len(chosen)} of {len(listed)} would be downloaded, {len(aside)} of them held out. Nothing was downloaded.")
        return 0 if chosen else 1
    report = fetch.fetch_github(args.top, licenses=licenses, max_mb=args.max_mb, held_out_every=args.held_out_every, token=token,
                                say=lambda text: print(text, file=sys.stderr, flush=True), **wanted)  # fmt: skip
    have = len(report.fetched) + len(report.kept)
    raw, aside = f"{fetch.RAW}/{fetch.FOLDER}", f"{fetch.RAW_HELD_OUT}/{fetch.FOLDER}"
    lines = [f"Downloaded {len(report.fetched)} repositories ({_megabytes(report.bytes)})"
             + (f"; {len(report.kept)} were already there" if report.kept else "") + f". GitHub listed {report.listed}."]
    if have:
        lines.append(f"They are in {raw}" + (f", and {len(report.held_out)} kept aside to judge a model with are in {aside}" if report.held_out else "") + ".")
    if report.skipped:
        reasons = Counter(reason.split(":")[0].split(",")[0] for reason in report.skipped.values())
        lines += ["", f"Left out ({len(report.skipped)}):"] + [f"  {count:>4}  {reason}" for reason, count in reasons.most_common()]
    if have:
        counted = Counter(entry["license"] for folder in (raw, aside) for entry in fetch.listed_sources(Path(folder)))
        lines += ["", "Licences (a recipe's data.licenses lists the ones you accept): "
                  + ", ".join(f"{name} {count}" for name, count in counted.most_common())]
        lines += ["", "Convert their documentation with:", f"  python -m llmframework convert --sources {raw}/{fetch.SOURCES_FILE}"]
        if report.held_out:
            lines.append(f"  python -m llmframework convert --sources {aside}/{fetch.SOURCES_FILE}")
    print("\n".join(lines))
    if report.stopped:
        print(f"\nstopped early: {report.stopped}", file=sys.stderr)
    return 0 if have and not report.stopped else 1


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
        "records_split": report.split,
        "longest_record_chars": report.longest,
        "notices": [{"source": n.source, "reason": n.reason, "detail": n.detail} for n in report.notices],
        "left_out": dict(report.left_out),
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
    if report.longest:
        lines += ["", f"The longest text record is {report.longest} characters: roughly {report.longest // 4} to "
                      f"{math.ceil(report.longest / 3)} tokens of English text. A stage's max_seq_len should be at least that."]  # fmt: skip
    if report.split:
        lines.append(f"{report.split} long document(s) were split into records of that size or less; "
                     f"--max-chars changes the size.")  # fmt: skip
    if report.left_out:
        lines += ["", f"Left out ({sum(report.left_out.values())}): not used, and nothing is wrong with them."]
        width = max(len(f"{count:,}") for count in report.left_out.values())
        for reason, count in report.left_out.items():
            lines.append(f"  {count:>{width},}  {corpora.LEFT_OUT.get(reason, reason)}")
    if report.notices:
        lines += ["", f"Check these files ({len(report.notices)}): they were converted, but may not have been read well."]
        for notice in report.notices[:LISTED]:
            lines.append(f"  {notice.reason}   {notice.source}: {notice.detail}")
        if len(report.notices) > LISTED:
            lines.append(f"  ... and {len(report.notices) - LISTED} more; --json lists them all")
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


def _pack(args: argparse.Namespace) -> int:
    source, out = Path(args.model), Path(args.out)
    if not (source / "config.json").is_file():
        raise ValueError(f"no model in {source}: a model is a folder with a config.json")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} already holds something: choose a new folder. A packed model is never written over")
    from llmframework.backends import ternary_experts

    sizes = ternary_experts.pack_model(source, out, args.precision)

    def gib(count: int) -> str:
        return f"{count / 2**30:.2f} GiB" if count >= 2**29 else f"{count / 2**20:.1f} MiB"

    before, after = sizes["experts_before"] + sizes["rest_before"], sizes["experts_after"] + sizes["rest_after"]
    print(f"Packed {source} into {out}.\n"
          f"  experts:          {gib(sizes['experts_before'])} -> {gib(sizes['experts_after'])}  (two bits a weight)\n"
          f"  the rest:         {gib(sizes['rest_before'])} -> {gib(sizes['rest_after'])}"
          f"{'' if args.precision else '  (unchanged)'}\n"
          f"  the whole model:  {gib(before)} -> {gib(after)}\n"
          f"These are the sizes of the weights in memory. The packed model is for running, not for more training.")  # fmt: skip
    return 0


def _layer_choice(text: str | None, folder: Path) -> list[int] | None:
    """The layers ``--layers`` names, of the model in ``folder``: None for every layer."""
    if text is None:
        return None
    from llmframework.backends import ternary_experts

    try:
        count = int(json.loads((folder / "config.json").read_text(encoding="utf-8"))["num_hidden_layers"])
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(f"{folder / 'config.json'} does not say how many layers the model has (num_hidden_layers)") from None
    return ternary_experts.layer_choice(text, count)


def _upcycle(args: argparse.Namespace) -> int:
    source, out = Path(args.model), Path(args.out)
    if not (source / "config.json").is_file():
        raise ValueError(f"no model in {source}: a model is a folder with a config.json")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} already holds something: choose a new folder. A model is never written over")
    from llmframework.backends import ternary_experts

    layers = _layer_choice(args.layers, source)
    sizes = ternary_experts.upcycle_checkpoint(source, out, experts=args.experts, top_k=args.top_k, init=args.init, seed=args.seed,
                                               layers=layers, packed=args.pack, precision=args.precision)  # fmt: skip

    def gib(count: int) -> str:
        return f"{count / 2**30:.2f} GiB" if count >= 2**29 else f"{count / 2**20:.1f} MiB"

    where = "every layer" if layers is None else f"{len(sizes['layers'])} layers ({_ranges(sizes['layers'])})"
    stored = "two bits a weight, for running" if args.pack else "32 bits a weight, for training"
    print(f"Wrote {source} to {out} with {args.experts} ternary experts beside the MLP of {where}.\n"
          f"  experts:          {gib(sizes['experts'])}  ({stored})\n"
          f"  the rest:         {gib(sizes['rest'])}\n"
          f"  the whole model:  {gib(sizes['experts'] + sizes['rest'])}, in {sizes['files']} weight file(s)")  # fmt: skip
    if args.init == "zero":
        print("The experts have not been trained, and start at zero: the model computes what the one it was made from computes.")
    else:
        print("The experts have not been trained, and start as copies of each layer's MLP: until they are trained the model\n"
              "does not compute what the one it was made from computes, and its answers are worse.")
    if args.pack:
        print("It is packed: a model for running, not for training. To train the experts, write it without --pack.")
    else:
        print(f"To train the experts, give `recipe` this model: --checkpoint NAME={out.as_posix()}. "
              f"To pack it for running: python -m llmframework pack {out.as_posix()} --out DIR")  # fmt: skip
    return 0


def _generate(args: argparse.Namespace) -> int:
    """Load a model and write text with it: the continuation of each prompt, as it is written."""
    source = Path(args.model)
    if not (source / "config.json").is_file():
        raise ValueError(f"no model in {source}: a model is a folder with a config.json")
    if args.max_new_tokens < 1 or args.temperature < 0:
        raise ValueError("--max-new-tokens is 1 or more, and --temperature 0 or more")
    from llmframework.backends.reference import _libraries, _load, _tokenizer_file
    from llmframework.devices import device_problem

    torch, transformers, _ = _libraries()
    from tokenizers import Tokenizer
    from transformers.generation.streamers import BaseStreamer

    tokenizer = Tokenizer.from_file(str(_tokenizer_file(source)))
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() and device_problem(torch, "cuda") is None else "cpu"
    else:
        device = args.device
        if device_problem(torch, device) is not None:
            raise ValueError(device_problem(torch, device))
    model = _load(transformers, source).eval()
    writer = getattr(model, "base", model)  # a model with ternary experts writes through the model inside it
    if not callable(getattr(writer, "generate", None)):
        raise ValueError(f"the model in {source} is of a kind this command cannot write text with")
    stored = next(parameter.dtype for parameter in model.parameters() if parameter.is_floating_point())
    precision = args.precision
    if precision is None and stored != torch.float32 and (device == "cpu" or (stored == torch.bfloat16 and not _fast_bf16(torch))):
        precision = "float32"  # 16 bits is slow or missing where the hardware has no arithmetic for it
    if precision is not None:
        model = model.to(getattr(torch, precision))
    model = model.to(device)
    used = precision or str(stored).rsplit(".", 1)[-1]
    held = sum(tensor.numel() * tensor.element_size() for tensor in list(model.parameters()) + list(model.buffers()))
    print(f"Loaded {source} on {'the GPU' if device == 'cuda' else 'the CPU'} in {used}: {held / 2**30:.2f} GiB of weights.", flush=True)

    class Printer(BaseStreamer):
        """Prints what the model writes as it writes it."""

        def __init__(self):
            self.ids: list[int] = []
            self.shown, self.prompt = "", True

        def put(self, value):
            if self.prompt:  # the first thing handed over is the prompt itself
                self.prompt = False
                return
            self.ids += value.reshape(-1).tolist()
            text = tokenizer.decode(self.ids)
            if not text.endswith("\ufffd"):  # a character still waiting for its last bytes
                print(text[len(self.shown):], end="", flush=True)
                self.shown = text

        def end(self):
            print(flush=True)

    end = getattr(model.config, "eos_token_id", None)
    end = end[0] if isinstance(end, (list, tuple)) and end else end

    def write(prompt: str) -> None:
        ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)
        if not ids.numel():
            raise ValueError("the prompt has no tokens")
        sampling = {"do_sample": True, "temperature": args.temperature} if args.temperature > 0 else {"do_sample": False}
        print(prompt, end="", flush=True)
        with torch.no_grad():
            writer.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new_tokens, streamer=Printer(),
                            pad_token_id=end if isinstance(end, int) else 0, **sampling)  # fmt: skip

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a console that cannot show a character shows a mark, not an error
    if args.prompt is not None:
        write(args.prompt)
        return 0
    print("Type a prompt and press Enter: the model continues it. An empty line or Ctrl+C ends.", flush=True)
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt.strip():
            break
        write(prompt)
    return 0


def _fast_bf16(torch) -> bool:
    """Whether the GPU computes in bfloat16 itself, not by a slower stand-in."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _ranges(numbers: Sequence[int]) -> str:
    """Whole numbers as written by hand: 0-3, 8, 20-27."""
    runs: list[list[int]] = []
    for number in sorted(numbers):
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)


def _write_recipe(args: argparse.Namespace) -> int:
    from llmframework import template
    from llmframework.backends.reference import describe_directory, describe_tokenizer_file

    out = Path(args.out)
    if out.exists():
        raise ValueError(f"{out} already exists: a recipe is never written over. Name another file with --out, or delete it")
    if bool(args.checkpoint) == bool(args.tokenizer):
        raise ValueError("give --checkpoint (a model to adapt) or --tokenizer (to train a new model from scratch): one of the two")
    if args.eval and len(args.eval) != len(args.data):
        raise ValueError(f"{len(args.data)} --data folder(s) but {len(args.eval)} --eval folder(s): give one --eval for each "
                         f"--data, in the same order")  # fmt: skip
    folders = [template.read_data_folder(Path(folder)) for folder in args.data]
    checkpoint = tokenizer = None
    if args.checkpoint:
        name, separator, folder = args.checkpoint.rpartition("=")
        where = Path(folder)
        if not (where / "config.json").is_file():
            raise ValueError(f"{where} is not a checkpoint folder: it has no config.json")
        checkpoint = describe_directory(where, name if separator else where.name)
        model = f"--checkpoint {checkpoint.id}={where.as_posix()}"
    else:
        where = Path(args.tokenizer)
        if not where.exists():
            raise ValueError(f"no such file or folder: {where}")
        tokenizer = describe_tokenizer_file(where)
        model = f"--tokenizer {where.as_posix()}"
    if args.expert_layers is not None and not args.ternary_experts:
        raise ValueError("--expert-layers says which layers --ternary-experts adds experts to: give both")
    expert_layers = _layer_choice(args.expert_layers, where) if args.expert_layers is not None and args.checkpoint else None
    recipe = template.build(
        folders, checkpoint=checkpoint, tokenizer=tokenizer, name=args.name, method=args.method, max_seq_len=args.max_seq_len,
        batch_size=args.batch_size, max_gpu_hours=args.max_gpu_hours, moe=args.moe, d_model=args.d_model,
        n_layers=args.n_layers, n_heads=args.n_heads, matmulfree=args.matmulfree,
        ternary_experts=args.ternary_experts, expert_layers=expert_layers,
    )  # fmt: skip
    if out.suffix.lower() == ".json":
        text = json.dumps(recipe, indent=2) + "\n"
    else:
        text = template.to_yaml(recipe, [
            f"{out.name}, written by `llmframework recipe` for the data and the model named on its command line.",
            "Change anything you like: `train` checks the whole recipe before it trains.",
        ])  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")

    held_out = dict(zip(args.data, args.eval))
    ordered = template.ordered_folders(folders)
    paths = {id(folder): given for folder, given in zip(folders, args.data)}
    what = f"adapting {checkpoint.id}" if checkpoint else "training a new model from scratch"
    if recipe["init"].get("blueprint", {}).get("family") == "matmulfree" or (checkpoint and checkpoint.family == "matmulfree"):
        what += ", a MatMul-free model (ternary weights, trained in full)"
    if args.moe:
        what += f", {'converted to' if checkpoint else 'as'} a mixture of {args.moe} experts"
    if args.ternary_experts:
        to = "every layer" if expert_layers is None else f"{len(expert_layers)} layers ({_ranges(expert_layers)})"
        what += f", with {args.ternary_experts} ternary experts added to {to} (only they are trained)"
    lines = [f"Wrote {out}: {len(ordered)} stage(s), {what}.", ""]
    width = max(len(stage["name"]) for stage in recipe["stages"])
    for number, (stage, folder) in enumerate(zip(recipe["stages"], ordered), start=1):
        lines.append(f"  {number}  {stage['name']:<{width}}  {stage['method']:<5}  on {Path(paths[id(folder)]).as_posix()}  "
                     f"({folder.records:,} {folder.kind} records)")  # fmt: skip
    if checkpoint is not None and template.model_license(checkpoint) is None:
        lines += ["", f"The model in {where} states no licence, so `train` will refuse it. Add a README.md to its folder "
                      f"that starts with ---, license: apache-2.0, --- (its real licence), and write the recipe again."]  # fmt: skip
    pairs = " ".join(f"--data {Path(paths[id(folder)]).as_posix()}"
                     + (f" --eval {Path(held_out[paths[id(folder)]]).as_posix()}" if held_out else "") for folder in ordered)  # fmt: skip
    lines += ["", "Train with:", f"  python -m llmframework train {out.as_posix()} {pairs} --out runs/{recipe['name']} {model}"]
    if not held_out:
        lines.append("  Add --eval DIR after each --data: held-out data, converted the same way. Without it nothing is promoted.")
    print("\n".join(lines))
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


def cut_records(dataset: Dataset, max_seq_len: int) -> tuple[int, int]:
    """How many of a dataset's records look longer than a stage's context, and how many
    there are. An estimate, from the length of the text: a record counts when it is well
    over (a quarter) the context at ``BYTES_PER_TOKEN`` bytes a token."""
    over = total = 0
    limit = 1.25 * max_seq_len * BYTES_PER_TOKEN
    for shard in dataset.manifest.shards:
        if not shard.loadable:
            continue
        with open(Path(dataset.root) / shard.path, "rb") as lines:
            for line in lines:
                if line.strip():
                    total += 1
                    over += len(record_text(json.loads(line)).encode("utf-8")) > limit
    return over, total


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
    elif ROUTED_TRANSFORMS & set(transforms):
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
    counted: dict[tuple[str, int], tuple[int, int]] = {}
    by_id = {dataset.manifest.id: dataset for dataset in datasets}
    for stage in recipe.stages:
        dataset = by_id.get(recipe.manifest_of(stage["name"]))
        if dataset is None:
            continue  # the run refuses this, with the reason
        key = (dataset.manifest.id, stage["max_seq_len"])
        if key not in counted:
            counted[key] = cut_records(dataset, stage["max_seq_len"])
        over, total = counted[key]
        if over:
            print(f"  Note: about {over} of {total} records for stage {stage['name']} look longer than its max_seq_len "
                  f"({stage['max_seq_len']} tokens) and will be cut to it. To use all of the text, convert again with "
                  f"--max-chars {3 * stage['max_seq_len']} or less, or raise max_seq_len.")  # fmt: skip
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


def template_methods() -> tuple[str, ...]:
    from llmframework.template import METHODS

    return METHODS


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
               '   {"path": "tickets.csv", "license": "Apache-2.0", "mapping": {"text": "description"}},\n'
               '   {"path": "stackoverflow.com", "license": "CC-BY-SA-4.0", "format": "stackexchange",\n'
               '    "options": {"min_score": 5, "tags": ["python"]}}]',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    one.add_argument("paths", nargs="*", metavar="PATH", help="what to convert, wherever it is: a file, a folder (every file under it), "
                     "or an archive of either (.zip, .tar, .tar.gz, .7z)")  # fmt: skip
    one.add_argument("--out", metavar="DIR",
                     help="the folder to write to; it must not already hold shards. Default: the folder that belongs to "
                          "where the raw data is: raw/NAME is converted into data/NAME, raw-held-out/NAME into eval/NAME")  # fmt: skip
    one.add_argument("--license", metavar="ID", help="the licence of these files, as an SPDX identifier such as "
                     "Apache-2.0 or CC-BY-4.0 (or LicenseRef-<name>). Without it they are quarantined")  # fmt: skip
    one.add_argument("--format", choices=FORMATS,
                     help="what the files already are, when their type alone does not say. alpaca, sharegpt, openai: "
                          "the layout of JSON or JSONL files written for another tool. stackexchange: a Stack Exchange "
                          "data dump (its folder, or Posts.xml). gutenberg: a folder of Project Gutenberg texts. docs: "
                          "a folder of Git repositories, for their documentation files. It says how to read them: "
                          "what is written is always this tool's own records")  # fmt: skip
    one.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                     help="an option of --format stackexchange (records=conversations|preferences, min_score, tags, "
                          "closed, rejected_score, gap, part=all|training|held_out, held_out_every), gutenberg (language, min_chars, unwrap, catalog) or docs "
                          "(min_chars); repeat for more")  # fmt: skip
    one.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, metavar="N",
                     help=f"split a document longer than N characters into several records, at paragraph and "
                          f"sentence ends (default {DEFAULT_MAX_CHARS}; 0 never splits). A stage cuts a record to its "
                          f"max_seq_len, so use about 3 characters for each token of it")  # fmt: skip
    one.add_argument("--map", action="append", default=[], metavar="NAME=FIELD",
                     help="where a field is in the files, e.g. text=description; repeat for more")  # fmt: skip
    one.add_argument("--sources", metavar="FILE", help="a JSON file listing sources, each with its own licence, format, mapping and options")
    one.add_argument("--root", metavar="DIR", help="the folder source paths are recorded relative to "
                     "(default: the deepest folder that contains every input)")  # fmt: skip
    one.add_argument("--json", action="store_true", help="print the result as JSON")
    one.add_argument("--finish", action="store_true",
                     help="finish a conversion that wrote its shards and stopped before its manifest (a shard could not "
                          "be read back): give the command as it was typed, and nothing is converted again")  # fmt: skip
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

    four = commands.add_parser(
        "recipe",
        help="write the recipe for the data and the model you have",
        description="Write a recipe. It has a stage for each --data folder, by what the folder holds: text is a "
                    "pretrain stage, conversations sft, preferences dpo, ratings kto, in that order whatever order "
                    "they are named in. The manifest ids, the model's revision, the tokenizer's hash and the "
                    "licences are read from the folders, so nothing is copied by hand. The other options are the "
                    "choices a recipe leaves; everything else can be changed in the file.",
        epilog="Example:  llmframework recipe --data data/docs --data data/chats --checkpoint checkpoints/base-model",
    )  # fmt: skip
    four.add_argument("--data", action="append", required=True, metavar="DIR",
                      help="a folder written by `convert`; repeat it for each kind of data")  # fmt: skip
    four.add_argument("--eval", action="append", default=[], metavar="DIR",
                      help="the held-out folder for each --data, in the same order: only used to print the train command")  # fmt: skip
    four.add_argument("--checkpoint", metavar="[NAME=]DIR",
                      help="the model to adapt: its folder, and optionally the name the recipe gives it (default: the folder's name)")  # fmt: skip
    four.add_argument("--tokenizer", metavar="FILE", help="a tokenizer.json: train a new model from scratch instead")
    four.add_argument("--name", help="the recipe's name (default: the model's name with -tuned, or my-model)")
    four.add_argument("--method", choices=template_methods(), default="lora",
                      help="how stages train: lora (default), qlora (least memory, needs a GPU) or full. The first "
                           "stage of a new or converted model is always full")  # fmt: skip
    four.add_argument("--max-seq-len", type=int, metavar="N",
                      help="the context length of every stage (default 1024, or what the model can read if that is less)")  # fmt: skip
    four.add_argument("--batch-size", type=int, metavar="N", help="examples in a step (default 4; 16 for a new model's first stage)")
    four.add_argument("--max-gpu-hours", type=float, default=24, metavar="H", help="the budget the run may not exceed (default 24)")
    four.add_argument("--moe", type=int, metavar="EXPERTS",
                      help="a mixture-of-experts model with this many experts: a new one with --tokenizer, or the "
                           "checkpoint converted to one")  # fmt: skip
    four.add_argument("--ternary-experts", type=int, metavar="EXPERTS",
                      help="with --checkpoint: add this many ternary experts beside every layer's MLP, and train them alone")
    four.add_argument("--expert-layers", metavar="LAYERS",
                      help="with --ternary-experts: the layers that get experts, numbered from 0: all (default), last:N, "
                           "first:N, or numbers and ranges such as 0,4,8 or 20-27. Fewer layers need less memory to train")  # fmt: skip
    four.add_argument("--matmulfree", action="store_true",
                      help="with --tokenizer: the new model is a MatMul-free one (ternary weights, no attention)")
    four.add_argument("--d-model", type=int, default=512, metavar="N", help="a new model's width (default 512)")
    four.add_argument("--n-layers", type=int, default=8, metavar="N", help="a new model's depth (default 8)")
    four.add_argument("--n-heads", type=int, default=8, metavar="N", help="a new model's attention heads (default 8)")
    four.add_argument("--out", default="recipe.yaml", metavar="FILE", help="the file to write (default recipe.yaml; .json writes JSON)")
    four.set_defaults(run=_write_recipe)

    five = commands.add_parser(
        "pack",
        help="write a model with ternary experts for running, its experts stored as two bits a weight",
        description="Write a finished model with ternary experts for running. Its experts are stored as the three "
                    "values they compute with, two bits a weight, and the packed model computes from those: an expert "
                    "then takes an eighth of the memory it takes at 16 bits. Everything else is stored as it is, or in "
                    "--precision. The packed model computes what the model it was made from computes, and cannot be "
                    "trained further: keep the model it was packed from.",
    )  # fmt: skip
    five.add_argument("model", help="the model's folder: the export of a run whose recipe added ternary experts")
    five.add_argument("--out", required=True, help="the folder to write the packed model to; it must be new or empty")
    five.add_argument("--precision", choices=("float32", "float16", "bfloat16"),
                      help="store everything but the experts in this precision (default: as it is). The reference backend "
                           "writes float32: float16 or bfloat16 halves that")  # fmt: skip
    five.set_defaults(run=_pack)

    seven = commands.add_parser(
        "upcycle",
        help="write a model as one with ternary experts, without training it",
        description="Write a dense model as a model with ternary experts beside its layers' MLPs, without training it "
                    "and without data. The model is read a weight at a time, so this needs little memory whatever "
                    "its size. The experts are untrained: by default they start at zero, and the model computes what "
                    "the one it was made from computes. Training them is `recipe` and `train` with the result as "
                    "the checkpoint, or with the original and --ternary-experts, which does both in one run.",
    )  # fmt: skip
    seven.add_argument("model", help="the model's folder: config.json, weights in the safetensors format, and its tokenizer")
    seven.add_argument("--experts", type=int, required=True, metavar="N", help="how many experts each layer is given: 2 or more")
    seven.add_argument("--out", required=True, metavar="DIR", help="the folder to write the model to; it must be new or empty")
    seven.add_argument("--layers", metavar="LAYERS",
                       help="the layers that get experts, numbered from 0: all (default), last:N, first:N, or numbers "
                            "and ranges such as 0,4,8 or 20-27")  # fmt: skip
    seven.add_argument("--top-k", type=int, default=1, metavar="K", help="how many experts read each token (default 1)")
    seven.add_argument("--init", choices=("zero", "copy"), default="zero",
                       help="how the experts start. zero (default): the model computes what it did. copy: each expert "
                            "is a ternary copy of its layer's MLP, as the paper starts them, which changes the model "
                            "until it is trained")  # fmt: skip
    seven.add_argument("--seed", type=int, default=1, help="what the routers' starting weights are drawn from (default 1)")
    seven.add_argument("--pack", action="store_true",
                       help="store the experts as two bits a weight: a small model for running, which cannot be trained")
    seven.add_argument("--precision", choices=("float32", "float16", "bfloat16"),
                       help="with --pack: store everything else in this precision (default: as the model has it)")
    seven.set_defaults(run=_upcycle)

    eight = commands.add_parser(
        "generate",
        help="load a model and write text with it, in the terminal",
        description="Load a model and have it continue a prompt, printing the text as it is written. With no --prompt, "
                    "it asks for prompts until an empty line. The prompt is continued as plain text: no chat template "
                    "is applied. Any model `train` or `upcycle` can load is loaded, a packed one included.",
    )  # fmt: skip
    eight.add_argument("model", help="the model's folder: config.json, its weights and tokenizer.json")
    eight.add_argument("--prompt", metavar="TEXT", help="the text to continue; without it, prompts are asked for one at a time")
    eight.add_argument("--max-new-tokens", type=int, default=200, metavar="N", help="how much to write, in tokens (default 200)")
    eight.add_argument("--temperature", type=float, default=0.0, metavar="T",
                       help="0 (default): always the likeliest token, the same text every time. Above 0: sampled")
    eight.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                       help="auto (default) uses a GPU if PyTorch can; cpu runs without one")
    eight.add_argument("--precision", choices=("float32", "float16", "bfloat16"),
                       help="run in this precision (default: as the model is stored, or float32 where the hardware "
                            "has no fast 16-bit arithmetic)")  # fmt: skip
    eight.set_defaults(run=_generate)

    six = commands.add_parser(
        "fetch",
        help="download published raw data into raw/: the most-starred GitHub repositories",
        description="Download raw training data from where it is published. github: the most-starred public "
                    "repositories that match, each as the archive of its default branch, into raw/github, with one "
                    "in every few kept aside in raw-held-out/github. Each folder gets a sources.json that records "
                    "every repository's own licence, for `convert --sources`, which reads their documentation "
                    "files. A repository with no licence GitHub can name is left out. Run the same command again "
                    "to continue: what is already there is kept.",
        epilog="Example:  llmframework fetch github --top 200 --language python --license MIT,Apache-2.0,BSD-3-Clause\n"
               "then:     llmframework convert --sources raw/github/sources.json\n"
               "A GITHUB_TOKEN in the environment raises GitHub's limit on searches; it is sent to GitHub's search only.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    six.add_argument("source", choices=("github",), help="where from")
    six.add_argument("--top", type=int, required=True, metavar="N", help=f"how many repositories, most stars first (at most {fetch.MOST})")
    six.add_argument("--language", metavar="NAME", help="only repositories mostly in this language, e.g. python")
    six.add_argument("--topic", metavar="NAME", help="only repositories with this topic, e.g. machine-learning")
    six.add_argument("--min-stars", type=int, default=1, metavar="N", help="only repositories with at least this many stars")
    six.add_argument("--license", action="append", default=[], metavar="ID[,ID]",
                     help="only repositories under one of these licences (SPDX identifiers). Default: any licence GitHub can name")  # fmt: skip
    six.add_argument("--max-mb", type=int, default=500, metavar="N", help="leave out a repository larger than this (default 500)")
    six.add_argument("--held-out-every", type=int, default=10, metavar="N",
                     help="one repository in this many goes to raw-held-out/github (default 10; 0 keeps none aside)")  # fmt: skip
    six.add_argument("--list", action="store_true", help="only list what would be downloaded")
    six.set_defaults(run=_fetch)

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
    except ImportError as error:
        missing = (getattr(error, "name", None) or "").split(".")[0]
        if not missing or missing == "llmframework":
            raise  # a fault of this project's own, not a library that is absent
        print(f"error: this command needs the Python package '{missing}', which is not installed in this Python. "
              "Install everything the project uses with `python install.py`, or run the same command in the "
              "container image, which has it: docker run --rm -v ${PWD}:/work llmframework COMMAND ... "
              "[backend_unavailable]", file=sys.stderr)  # fmt: skip
        return 2
    except KeyboardInterrupt:
        print("\nstopped. Run the same command with --resume to continue from the last checkpoint.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
