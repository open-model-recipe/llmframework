"""Install everything llmframework needs, and check that it is all there.

    python install.py                 install, then check
    python install.py --older-gpu     with a PyTorch that still runs on GTX 10-series and earlier cards
    python install.py --torch "..."   with the PyTorch you name, written as pip would be given it
    python install.py --check         only check; install nothing
    python install.py --no-mmfreelm   without the GPU kernels for MatMul-free models
    python install.py --venv DIR      into a new Python environment in DIR, made for it (with any option above)

Run it once, with the Python you will use, from anywhere. It installs into that Python:
this project; the training engine (LLaMA-Factory) with PyTorch, transformers and PEFT;
the readers for PDF and Excel files; PyYAML for recipes; and the test tools. In a bare
Linux container it also installs a C compiler, which PyTorch uses on a GPU. That is a
download of about 2 GB, shown as it goes.

Last, where they can run, it installs the GPU kernels that train a MatMul-free model
faster (mmfreelm, from its repository, and on Windows the Triton it needs). Nothing
depends on them: without them such a model is trained by this project's own code.

It ends by checking each part and whether PyTorch can use a GPU, and exits with 0 only if
every command can run. After that a command is `python -m llmframework <command>`.

On Windows, a Python whose packages go into a very long folder (the Microsoft Store's
does) cannot hold PyTorch: Windows allows a path 260 characters. The script says so
before it downloads anything; `--venv C:\\llmvenv` then installs into an environment in
a short path, whose Python is `C:\\llmvenv\\Scripts\\python`.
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
    ("mmfreelm", "mmfreelm", "mmfreelm", "training a MatMul-free model faster on a GPU (it trains without it)", False),
)
# The GPU kernels of the MatMul-free model's authors (Apache-2.0). Not on PyPI, so it is
# installed from its repository, at the commit this project was written against.
MMFREELM = "git+https://github.com/ridgerchu/matmulfreellm@8222c153636c04bc322f1c99d927ff4499c40a06"
# The Triton minor version that the Windows build of Triton names for each PyTorch 2.x.
TRITON_WINDOWS = {4: 1, 5: 1, 6: 2, 7: 3, 8: 4, 9: 5, 10: 6}

# What the kernels need to know of the machine, asked of the Python being installed into.
_GPU = """
import json
try:
    import torch
    print(json.dumps({"torch": torch.__version__,
                      "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None}))
except Exception:
    print(json.dumps({"torch": None, "capability": None}))
"""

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


def kernel_steps(python: str, platform: str, torch: str | None, capability: list[int] | None,
                 git: bool) -> tuple[list[list[str]], str | None]:  # fmt: skip
    """The commands that install mmfreelm, or why it is not installed here.

    Its kernels are written in Triton and run on a CUDA GPU only. On Linux PyTorch
    brings Triton, so mmfreelm is always installed and is simply not used on a machine
    it cannot run on. On Windows Triton is a separate build (triton-windows) that supports
    RTX 30-series cards and newer, and RTX 20-series and GTX 16-series ones up to its
    version 3.2 only, so there it is installed only when such a card is found."""
    if not git:
        return [], "git was not found, and it is installed from its repository"
    steps: list[list[str]] = []
    if platform == "win32":
        if capability is None:
            return [], "PyTorch cannot use a GPU here, and its kernels run only on one"
        if tuple(capability) < (7, 5):
            return [], "its kernels are written in Triton, which does not support a GTX 10-series card or older"
        try:
            minor = int((torch or "").split(".")[1])
        except (IndexError, ValueError):
            return [], "the version of PyTorch could not be read"
        if minor < 4:
            return [], "Triton for Windows needs PyTorch 2.4 or newer"
        # Past the end of the table its rule is carried on (one Triton minor a PyTorch minor).
        triton = TRITON_WINDOWS.get(minor, minor - 4)
        if tuple(capability) < (8, 0) and triton > 2:
            return [], ("its kernels are written in Triton, which on Windows supports an RTX 20-series or GTX 16-series "
                        "card only with PyTorch 2.6 or older")  # fmt: skip
        steps.append([python, "-m", "pip", "install", "-U", f"triton-windows>=3.{triton},<3.{triton + 1}"])
    elif not platform.startswith("linux"):
        return [], "its kernels need Linux or Windows with an NVIDIA GPU"
    # Its setup script imports PyTorch, so it is built in this environment, not an empty one.
    steps.append([python, "-m", "pip", "install", "einops", "setuptools", "wheel"])
    steps.append([python, "-m", "pip", "install", "--no-build-isolation", "--no-deps", MMFREELM])
    return steps, None


def install_kernels() -> None:
    """Install mmfreelm where it can run. Never fatal: a MatMul-free model trains without it."""
    try:
        asked = subprocess.run([sys.executable, "-P", "-c", _GPU], capture_output=True, text=True)
        machine = json.loads(asked.stdout.strip().splitlines()[-1])
    except (OSError, IndexError, ValueError):
        machine = {"torch": None, "capability": None}
    steps, why = kernel_steps(sys.executable, sys.platform, machine["torch"], machine["capability"], shutil.which("git") is not None)
    if why is None:
        print("\nInstalling the GPU kernels for MatMul-free models (mmfreelm).", flush=True)
        for step in steps:
            print("\n> " + " ".join(step), flush=True)
            if subprocess.call(step) != 0:
                why = "the command above failed"
                break
    if why is not None:
        print(f"\nThe GPU kernels for MatMul-free models (mmfreelm) were not installed: {why}.\n"
              f"Nothing else needs them: such a model is then trained by this project's own code, more slowly.", flush=True)  # fmt: skip


# The longest path among PyTorch's files, below the folder packages are installed into.
LONGEST_FILE = len(r"torch\include\ATen\native\transformers\cuda\mem_eff_attention\iterators"
                   r"\predicated_tile_access_iterator_residual_last.h") + 10  # and a little for other packages
WINDOWS_PATH = 259  # the characters of a path, where long paths are not turned on


def _writable(folder: str) -> bool:
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def packages_folder() -> str:
    """Where pip puts what this Python installs: its own folder, or the user's if that one cannot be written."""
    import site
    import sysconfig

    own = sysconfig.get_paths()["purelib"]
    return own if sys.prefix != sys.base_prefix or _writable(own) else site.getusersitepackages()


def long_paths() -> bool:
    """Whether Windows has been told to allow paths longer than 260 characters."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return bool(winreg.QueryValueEx(key, "LongPathsEnabled")[0])
    except (ImportError, OSError):
        return False


def too_long(folder: str, *, windows: bool, long_paths: bool) -> bool:
    """Whether PyTorch's files would not fit below ``folder``."""
    return windows and not long_paths and len(folder) + 1 + LONGEST_FILE > WINDOWS_PATH


def too_long_message(folder: str, options: list[str]) -> str:
    again = " ".join(["python install.py", *options, "--venv C:\\llmvenv"])
    return (
        "This Python installs packages into a folder whose path is too long for Windows:\n"
        f"    {folder}   ({len(folder)} characters)\n"
        "PyTorch has files that would not fit in the 260 characters Windows allows a path, so the\n"
        "installation would stop part-way. Nothing was installed. Install into a Python environment\n"
        "in a short path instead, which this makes for you:\n\n"
        f"    {again}\n\n"
        "and then run commands with that environment's Python:\n\n"
        "    C:\\llmvenv\\Scripts\\python -m llmframework <command>\n\n"
        "(The other way is to turn on long paths in Windows, as an administrator:\n"
        "https://pip.pypa.io/warnings/enable-long-paths)"
    )


def environment_python(folder: str, windows: bool) -> Path:
    return Path(folder) / ("Scripts/python.exe" if windows else "bin/python")


def install_into(folder: str, options: list[str]) -> int:
    """Make a Python environment in ``folder`` if there is none, and run this script with its Python."""
    python = environment_python(folder, os.name == "nt")
    if not python.is_file():
        print(f"Making a Python environment in {folder}", flush=True)
        if subprocess.call([sys.executable, "-m", "venv", folder]) != 0 or not python.is_file():
            print(f"\nA Python environment could not be made in {folder}.", flush=True)
            return 1
    status = subprocess.call([str(python), str(HERE / "install.py"), *options])
    print(f"\nThis was installed into {folder}. Run commands with its Python:\n    {python} -m llmframework <command>", flush=True)
    return status


def _needs_compiler() -> bool:
    """In a bare Linux container: no C compiler, and the means to install one."""
    return (sys.platform.startswith("linux") and shutil.which("gcc") is None and shutil.which("apt-get") is not None
            and getattr(os, "geteuid", lambda: 1)() == 0)  # fmt: skip


def install(torch: str | None, kernels: bool = True) -> bool:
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
    if kernels:
        install_kernels()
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
        lines.append("Ready. Commands are typed as:  python -m llmframework <command>   (fetch, convert, recipe, train, upcycle, pack, generate, describe)")
    return "\n".join(lines), not missing


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        print(f"llmframework needs Python 3.11 or newer; this is {sys.version.split()[0]}.")
        return 2
    arguments = list(sys.argv[1:] if argv is None else argv)
    torch, check_only, kernels, venv = None, False, True, None
    given: list[str] = []  # the options as typed, without --venv
    while arguments:
        option = arguments.pop(0)
        if option == "--venv" and arguments:
            venv = arguments.pop(0)
            continue
        given += [option, f'"{arguments[0]}"'] if option == "--torch" and arguments else [option]
        if option == "--older-gpu":
            torch = OLDER_GPU
        elif option == "--check":
            check_only = True
        elif option == "--no-mmfreelm":
            kernels = False
        elif option == "--torch" and arguments:
            torch = arguments.pop(0)
        else:
            print(__doc__)
            return 0 if option in ("-h", "--help") else 2
    if venv is not None:
        return install_into(venv, [word.strip('"') for word in given])
    if not check_only:
        folder = packages_folder()
        if too_long(folder, windows=os.name == "nt", long_paths=long_paths()):
            print(too_long_message(folder, given))
            return 2
        if not install(torch, kernels):
            return 1
    text, ready = report(probe(), shutil.which("gcc") is not None or shutil.which("cc") is not None, sys.platform.startswith("linux"))
    print(text)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
