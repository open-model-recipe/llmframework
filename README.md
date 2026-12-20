<p align="center">
  <img src="assets/logo.svg" width="128" height="128" alt="llmframework logo: a graphics card with two fans">
</p>

# llmframework

A model-agnostic, provenance-first tool for producing language models: adapt an existing
checkpoint (`base`, the default, e.g. Olmo 3) or initialise a new one (`scratch`), with
pinned data, cost estimates up front, deterministic training order and promotion gates.

**Status: specification under review. Nothing is implemented yet.** The package contains
interface stubs, and the contract tests fail on purpose until the spec is agreed.

| Read | For |
|---|---|
| [docs/SPEC.md](docs/SPEC.md) | the specification, with numbered invariants |
| [docs/REVIEW.md](docs/REVIEW.md) | ambiguities, missing invariants and failure modes found in the first draft |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the minimal vertical slice, file layout and backend adapter contract |
| [tests/](tests/) | one contract test per invariant |

## Run the contract tests

```
python -m pip install pytest
python -m pytest
```

Expected today: every test fails with `NotImplementedError`.

## Licence

[Apache-2.0](LICENSE).
