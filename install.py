"""Install everything llmframework needs, and check that it is all there.

    python install.py                 install, then check
    python install.py --older-gpu     with a PyTorch that still runs on GTX 10-series and earlier cards
    python install.py --torch "..."   with the PyTorch you name, written as pip would be given it
    python install.py --check         only check; install nothing

Run it once, with the Python you will use, from anywhere. It installs into that Python:
this project; the training engine (LLaMA-Factory) with PyTorch, transformers and PEFT;
the readers for PDF and Excel files; PyYAML for recipes; and the test tools. In a bare
Linux container it also installs a C compiler, which PyTorch uses on a GPU. That is a
download of about 2 GB, shown as it goes.

It ends by checking each part and whether PyTorch can use a GPU, and exits with 0 only if
every command can run. After that a command is `python -m llmframework <command>`.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent  # not resolve(): a mapped drive stays the path it was given as
# Recent PyTorch builds have no code for older cards; this one was run on a GTX 1080 Ti.
OLDER_GPU = "torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126"
NOT_COPIED = shutil.ignore_patterns(".git", ".venv", ".claude", "__pycache__", "*.egg-info", ".pytest_cache", "runs")
# What is checked: (name shown, the distribution, the module, what it is for, whether a command fails without it).
PARTS = (
    ("llmframework", "llmframework", "llmframework", "this project", True),
    ("PyTorch", "torch", "torch", "training", True),
    ("transformers", "transformers", "transformers", "training", True),
    ("PEFT", "peft", "peft", "LoRA", True),
    ("tokenizers", "tokenizers", "tokenizers", "tokenizers", True),
    ("LLaMA-Factory", "llamafactory", "llamafactory", "QLoRA, DPO, KTO and reward models", True),
    ("PyYAML", "pyyaml", "yaml", "recipes written as YAML", True),
    ("pypdf", "pypdf", "pypdf", "converting PDF files", True),
    ("openpyxl", "openpyxl", "openpyxl", "converting .xlsx files", True),
    ("xlrd", "xlrd", "xlrd", "converting .xls files", True),
    ("bitsandbytes", "bitsandbytes", "bitsandbytes", "QLoRA (not available on every platform)", False),
)

# Run by the Python being checked, in a new process, so that what was just installed is
# seen, and a library that cannot be loaded (a blocked DLL, say) is an answer, not a crash.
_PROBE = """
import importlib.metadata, importlib.util, json, sys, warnings
parts, found = json.loads(sys.argv[1]), {}
for name, distribution, module, _, _ in parts:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    if spec is None or spec.origin is None:
        continue
    try:
        found[name] = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        found[name] = "installed"
gpu = {"usable": False, "name": None, "problem": None}
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import torch
    from llmframework.devices import device_problem
    gpu["problem"] = device_problem(torch, "cuda")
    gpu["usable"] = gpu["problem"] is None
    if torch.cuda.is_available():
        gpu["name"] = torch.cuda.get_device_name(0)
except Exception as error:
    if "PyTorch" in found:
        gpu["problem"] = "PyTorch is installed but cannot be loaded: " + type(error).__name__ + ": " + str(error)
        found["PyTorch"] = None
print(json.dumps({"found": found, "gpu": gpu}))
"""


def setup_steps(python: str, source: Path, *, torch: str | None, compiler: bool, editable: bool) -> list[list[str]]:
    """The commands that install everything, in order."""
    steps: list[list[str]] = []
    if compiler:  # PyTorch compiles some GPU kernels the first time they are used
        steps += [["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", "--no-install-recommends", "gcc"]]
    if torch:  # before the project, so that pip keeps it and does not fetch the newest
        steps.append([python, "-m", "pip", "install", *shlex.split(torch)])
    steps.append([python, "-m", "pip", "install", *(["-e"] if editable else []), f"{source}[dev]"])
    return steps


def _needs_compiler() -> bool:
    """In a bare Linux container: no C compiler, and the means to install one."""
    return (sys.platform.startswith("linux") and shutil.which("gcc") is None and shutil.which("apt-get") is not None
            and getattr(os, "geteuid", lambda: 1)() == 0)  # fmt: skip


def install(torch: str | None) -> bool:
    source, editable = HERE, True
    if not os.access(HERE, os.W_OK):  # mounted read-only: pip builds in the folder it installs from
        source, editable = Path(tempfile.mkdtemp(prefix="llmframework-")) / "llmframework", False
        shutil.copytree(HERE, source, ignore=NOT_COPIED)
    print("Installing llmframework and what it trains with. The first time this downloads about 2 GB.", flush=True)
    for step in setup_steps(sys.executable, source, torch=torch, compiler=_needs_compiler(), editable=editable):
        print("\n> " + " ".join(step), flush=True)
        if subprocess.call(step) != 0:
            print("\nThe command above failed, so the installation is not complete.", flush=True)
            return False
    return True


def _seven_zip() -> bool:
    """Whether the 7-Zip program is here: pip cannot install it, and only .7z archives need it."""
    if any(shutil.which(name) for name in ("7z", "7zz", "7za", "7zr")):
        return True
    return any(os.environ.get(variable) and (Path(os.environ[variable]) / "7-Zip" / "7z.exe").is_file()
               for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"))  # fmt: skip


def probe() -> dict:
    """What the Python running this has installed, and whether its PyTorch can use a GPU."""
    result = subprocess.run([sys.executable, "-P", "-c", _PROBE, json.dumps(PARTS)], capture_output=True, text=True)
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"found": {}, "gpu": {"usable": False, "name": None, "problem": (result.stderr or "the check could not run").strip()}}


def report(state: dict, compiler: bool, linux: bool) -> tuple[str, bool]:
    """The check, as text, and whether every command can run."""
    found, gpu = state["found"], state["gpu"]
    lines, missing = ["", "Installed with this Python:"], []
    width = max(len(name) for name, *_ in PARTS)
    for name, _, _, purpose, required in PARTS:
        version = found.get(name)
        if version:
            lines.append(f"  {name:<{width}}  {version}")
        else:
            lines.append(f"  {name:<{width}}  {'MISSING' if required else 'not installed'}: needed for {purpose}")
            if required:
                missing.append(name)
    if linux:
        lines.append(f"  {'C compiler':<{width}}  " + ("found" if compiler else "not found: PyTorch may need one (gcc) on a GPU"))
    lines.append(f"  {'7-Zip':<{width}}  " + ("found" if _seven_zip() else "not found: needed only to read .7z archives, such as a Stack "
                                                "Exchange data dump (https://www.7-zip.org, or `apt install 7zip`)"))  # fmt: skip
    lines.append("")
    if gpu["usable"]:
        lines.append(f"GPU: {gpu['name']}. PyTorch can train on it.")
    elif found.get("PyTorch"):
        lines += [f"GPU: none that PyTorch can use. {gpu['problem'] or ''}".rstrip(),
                  "  Training will run on the CPU, which is only fast enough to try things out. For a GPU, install",
                  "  again with the PyTorch build pytorch.org gives for your card:  python install.py --torch \"...\"",
                  "  or, for a GTX 10-series or earlier card:  python install.py --older-gpu"]  # fmt: skip
    elif gpu["problem"]:
        lines.append(gpu["problem"])
    lines.append("")
    if missing:
        lines.append(f"Not ready: {', '.join(missing)} missing. Run `python install.py` again and read what pip prints.")
    else:
        lines.append("Ready. Commands are typed as:  python -m llmframework <command>   (convert, recipe, train, describe)")
    return "\n".join(lines), not missing


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        print(f"llmframework needs Python 3.11 or newer; this is {sys.version.split()[0]}.")
        return 2
    arguments = list(sys.argv[1:] if argv is None else argv)
    torch, check_only = None, False
    while arguments:
        option = arguments.pop(0)
        if option == "--older-gpu":
            torch = OLDER_GPU
        elif option == "--check":
            check_only = True
        elif option == "--torch" and arguments:
            torch = arguments.pop(0)
        else:
            print(__doc__)
            return 0 if option in ("-h", "--help") else 2
    if not check_only and not install(torch):
        return 1
    text, ready = report(probe(), shutil.which("gcc") is not None or shutil.which("cc") is not None, sys.platform.startswith("linux"))
    print(text)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
