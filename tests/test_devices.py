"""Telling an unusable GPU from a usable one before any work starts (SPEC §12, B10).

PyTorch is faked: the cases below are the ones met on real machines (a driver older than
the PyTorch build, a card the build no longer carries code for), which no CI machine has.
"""

import types
import warnings

import pytest

from llmframework.devices import device_problem, unsupported_card

MODERN_BUILD = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]  # PyTorch 2.16 for CUDA 13.2
OLDER_BUILD = ["sm_50", "sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]


class Tensor:
    def __getitem__(self, index):
        return self

    def __matmul__(self, other):
        return self

    def sum(self):
        return 0.0


def fake_torch(*, available=True, built=True, warning=None, capability=(8, 6), archs=MODERN_BUILD, fails=None):
    def is_available():
        if warning:
            warnings.warn(warning, UserWarning)
        return available

    def zeros(shape, device=None):
        if fails:
            raise RuntimeError(fails)
        return Tensor()

    cuda = types.SimpleNamespace(
        is_available=is_available,
        current_device=lambda: 0,
        get_device_name=lambda index: "Synthetic GPU",
        get_device_capability=lambda index: capability,
        get_arch_list=lambda: archs,
    )
    return types.SimpleNamespace(
        __version__="2.16.0+cu132",
        cuda=cuda,
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(is_built=lambda: built)),
        device=lambda name: name if not isinstance(name, str) else types.SimpleNamespace(
            type=name.split(":")[0], index=int(name.split(":")[1]) if ":" in name else None),
        zeros=zeros,
        tensor=lambda values, device=None: Tensor(),
    )  # fmt: skip


@pytest.mark.parametrize(
    "capability, built_for, supported",
    [
        ((6, 1), MODERN_BUILD, False),  # GTX 1080 Ti on a CUDA 13 build
        ((6, 1), OLDER_BUILD, True),  # the same card on a CUDA 12.6 build
        ((8, 9), MODERN_BUILD, True),  # newer revision of a generation the build covers
        ((7, 0), MODERN_BUILD, False),  # older revision of that generation
        ((12, 0), MODERN_BUILD, True),
        ((6, 1), [], True),  # the build does not say: nothing to judge by
    ],
)
def test_a_card_is_supported_by_a_build_for_its_generation_at_the_same_or_an_older_revision(capability, built_for, supported):
    """B10"""
    reason = unsupported_card(capability, built_for)
    assert (reason is None) == supported
    if reason:
        assert f"{capability[0]}.{capability[1]}" in reason and "7.5" in reason


def test_a_cpu_is_always_usable():
    """B10: nothing about CUDA is even asked."""
    assert device_problem(fake_torch(available=False, built=False), "cpu") is None


def test_a_working_gpu_has_no_problem():
    assert device_problem(fake_torch(), "cuda") is None
    assert device_problem(fake_torch(), "cuda:0") is None


def test_a_driver_older_than_the_pytorch_build_is_named_as_the_cause():
    """B10: PyTorch only says this in a warning, then reports that there is no GPU."""
    torch = fake_torch(available=False, warning="The NVIDIA driver on your system is too old (found version 12060).")
    problem = device_problem(torch, "cuda")
    assert "Update the NVIDIA driver" in problem and "whl/cu126" in problem


def test_a_cpu_only_build_is_named_as_the_cause():
    """B10"""
    assert "CPU-only build" in device_problem(fake_torch(available=False, built=False), "cuda")


def test_a_card_the_build_has_no_code_for_is_refused_before_anything_runs():
    """B10: otherwise the first operation fails with "no kernel image is available"."""
    problem = device_problem(fake_torch(capability=(6, 1)), "cuda")
    assert "Synthetic GPU" in problem and "6.1" in problem and "whl/cu126" in problem


def test_a_gpu_that_fails_a_trivial_operation_is_unusable_whatever_the_build_says():
    """B10: the list of supported cards can be incomplete; running something is the proof."""
    problem = device_problem(fake_torch(fails="CUDA error: no kernel image is available"), "cuda")
    assert "no kernel image" in problem


def test_checking_a_device_leaves_no_warnings_behind():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        device_problem(fake_torch(available=False, warning="The NVIDIA driver on your system is too old"), "cuda")
