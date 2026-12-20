"""llmframework: a model-agnostic, provenance-first recipe tool for producing LLMs.

Status: the core is implemented and covered by the contract tests in ``tests/``: ingestion,
manifests, recipe validation and preflight, resource estimation, the deterministic
dataloader, guardrails, post-training locks and curricula, reward acceptance and promotion
gates. Training backends (``llmframework.backends``) are a contract only: no adapter exists
yet. The specification is ``docs/SPEC.md``.
"""

__version__ = "0.1.0"
