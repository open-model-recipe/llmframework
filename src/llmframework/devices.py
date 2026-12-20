"""Whether PyTorch can actually run on a device, and what to do when it cannot.

A GPU can be present and still be unusable: the driver may be older than the CUDA version
PyTorch was built for, or the PyTorch build may no longer carry code for an older card.
PyTorch reports both late, as a warning or as an error from the first operation. These
checks run first and say what to change.

``torch`` is passed in: this module imports nothing heavy.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

OLDER_BUILD_HINT = (
    "install a PyTorch build for an older CUDA version, which keeps support for older cards, e.g. "
    "pip install torch==<version> --index-url https://download.pytorch.org/whl/cu126 "
    "(see https://download.pytorch.org/whl/cu126/torch/ for the versions available)"
)


def unsupported_card(capability: tuple[int, int], built_for: Sequence[str]) -> str | None:
    """Why a card of this compute capability cannot run a PyTorch build, or None if it can.

    ``built_for`` is ``torch.cuda.get_arch_list()``, e.g. ``["sm_75", "sm_80", "sm_120"]``.
    A build made for capability X.y runs on cards X.z with z >= y: same generation, same or
    newer revision.
    """
    built = []
    for name in built_for:
        digits = name.rsplit("_", 1)[-1]
        if name.startswith("sm_") and digits.isdigit() and len(digits) >= 2:
            built.append((int(digits[:-1]), int(digits[-1])))
    if not built:
        return None  # the build does not say what it supports: nothing to judge by
    major, minor = capability
    if any(major == built_major and minor >= built_minor for built_major, built_minor in built):
        return None
    listed = ", ".join(f"{a}.{b}" for a, b in sorted(built))
    return f"this card has compute capability {major}.{minor}, and this PyTorch build only supports {listed}"


def device_problem(torch: Any, device: Any) -> str | None:
    """Why training cannot run on ``device``, with what to do about it; None if it can."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        available = torch.cuda.is_available()
    said = " ".join(str(warning.message) for warning in caught)
    if not available:
        if "driver" in said.lower() and "too old" in said.lower():
            return (
                f"PyTorch {torch.__version__} was built for a newer CUDA version than the NVIDIA driver on this "
                f"machine supports. Update the NVIDIA driver, or {OLDER_BUILD_HINT}"
            )
        if not torch.backends.cuda.is_built():
            return (
                f"PyTorch {torch.__version__} is a CPU-only build. Install a CUDA build "
                f"(https://pytorch.org/get-started/locally/); on Windows, pip installs the CPU-only one by default"
            )
        return f"PyTorch {torch.__version__} cannot see a CUDA GPU on this machine" + (f": {said}" if said else "")
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            name = torch.cuda.get_device_name(index)
            reason = unsupported_card(tuple(torch.cuda.get_device_capability(index)), torch.cuda.get_arch_list())
            if reason is None:  # the list can be incomplete: the only real proof is to run something
                table = torch.zeros((4, 4), device=device)
                float((table[torch.tensor([0, 1], device=device)] @ table).sum())
    except Exception as error:  # noqa: BLE001 - whatever the device raises is the answer
        return f"{name if 'name' in locals() else device} failed a trivial operation: {type(error).__name__}: {error}"
    if reason is not None:
        return f"{name}: {reason}. To use it, {OLDER_BUILD_HINT}"
    return None
