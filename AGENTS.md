# Agent instructions

- Read [research direction](docs/research-direction.md) and
  [architecture](docs/architecture.md) before changing the model.
- Keep concepts focused on one responsibility. Reuse existing concepts before
  introducing new ones; avoid speculative interfaces and generic wrappers.
- Name types and operations by their actual responsibility. Private classes and
  helpers use a leading underscore. Give public types their actual domain names,
  not underscore-prefixed names just because their implementation is internal.
- Prefix Python implementation modules with `_` when their public symbols are
  re-exported by a package facade. Import across packages through their
  `__init__.py` entry points. Directly imported modules, such as `cli.py`,
  have no leading underscore. Declare public exports with `__all__`.
- Preserve explicit, editable semantic axes, observations and score contributions.
  Do not introduce fixed sentence schemas, special world operations, or
  hand-written answer rules, even as model data. Test general scoring first.
- Do not add special cases for particular words, control symbols, patterns,
  examples or expected outputs in code or data. Never add compensating score
  terms to recover a test result. Preserve the target and report the failure.
  Express model changes as general rules and test them on contrasting inputs.
- Keep vector comparisons in semantic, shapes and slots in relational,
  alternatives in possibility, evidence integration in scoring, branch-local
  facts in memory and execution in inference. Keep core independent of text.
  Word order, grammar, text search and rendering belong in language.
  Never combine facts from incompatible interpretations.
- Store concept coordinates sparsely. An omitted coordinate has value zero in
  concept comparison. Keep constraints and missing observations distinct.
  Do not label uncalibrated scores as
  probabilities or conflate semantic similarity with logical equivalence.
- Use unit tests for individual operations and integration tests for behavior
  spanning boundaries. Keep test values understandable in place.
  Follow [evaluation](docs/evaluation.md) when an expected reading depends
  on background knowledge or an ambiguous choice.
- Write repository content, commits and PRs in English. Run
  `uv run pytest` and `uv run ruff check .` before delivery.
- Keep model rules readable independently of optimization details. Isolate
  indexing, memoization, pruning and vectorized kernels from the definitions
  of matching, composition and scoring. Check optimized paths against small
  examples that express the intended semantics.
