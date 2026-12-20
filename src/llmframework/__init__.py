"""llmframework: a model-agnostic, provenance-first recipe tool for producing LLMs.

The core (ingestion, manifests, recipe validation and preflight, resource estimation, the
deterministic dataloader, the run loop, guardrails, locks, curricula and promotion gates)
imports nothing outside the standard library. Training is done by a backend
(``llmframework.backends``): the reference backend or LLaMA-Factory. The command line is
``llmframework.cli``. The specification is ``docs/SPEC.md``.
"""

__version__ = "0.1.0"
