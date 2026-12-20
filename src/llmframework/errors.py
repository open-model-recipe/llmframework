"""Exception hierarchy.

Every error carries ``codes``: stable, machine-readable problem identifiers such as
``"tokenizer_mismatch"``. Messages may be reworded freely; codes are part of the contract
and are what tests and tooling match on. Validation and preflight collect *all* problems,
so one error can carry several codes.
"""

from __future__ import annotations

from typing import Iterable


class RecipeError(Exception):
    def __init__(self, message: str = "", codes: Iterable[str] = ()):
        super().__init__(message)
        self.codes: tuple[str, ...] = tuple(codes)


class ManifestError(RecipeError):
    """The manifest is malformed or incomplete."""


class TamperError(ManifestError):
    """Data or manifest content does not match its recorded hash."""


class ValidationError(RecipeError):
    """The recipe document is invalid on its own (static check)."""


class PreflightError(RecipeError):
    """The recipe is well formed but disagrees with the world it would run in."""


class ResourceError(RecipeError):
    """Nothing fits the available memory or budget."""


class CalibrationError(RecipeError):
    """A benchmark calibration is unusable, edited, or was made for something else."""


class ResumeError(RecipeError):
    """A saved loader state does not belong to this manifest or configuration."""


class ProvenanceLockError(RecipeError):
    """A constitution, teacher or judge is unpinned or has drifted from its lock."""


class ScheduleError(RecipeError):
    """A curriculum is out of order or a stage was skipped."""


class RewardIntegrityError(RecipeError):
    """A reward is unverified or the episode tampered with protected files."""


class BackendError(RecipeError):
    """A training engine failed, or did something the core cannot work with."""
