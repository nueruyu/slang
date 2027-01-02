# Agent instructions

## Model changes

- Read the [conceptual model](docs/conceptual-model.md), [research direction](docs/research-direction.md)
  and [architecture](docs/architecture.md). Follow the [research method](docs/research-method.md).
- Use the [domain terminology](docs/terminology.md). Keep the
  [evaluation contract](docs/possibility-evaluation.md) distinct from current
  behavior; align implementation names with domain meanings, not the reverse.
- Preserve agreed principles. Fix implementation mismatches directly. Surface
  changes to a principle or a genuinely unresolved tradeoff before adopting it.
  Keep experimental formulas and implementation conveniences out of the domain model.
- Keep axes, observations and contributions inspectable. Express behavior
  through general operations. Never encode a target answer, fixed sentence
  schema, word-specific branch or compensating score in code or data.
- Before changing behavior, identify or update its normative specification.
  Derive a minimal test's expected values from that specification, independently
  of the implementation, and verify the test fails before fixing the code.
  Cover each execution path, including optimized and direct-core paths.
  Existing-output equivalence is a secondary check, never justification for
  preserving a specification violation or changing an expectation to match code.
  A document written from existing code is not evidence of design agreement.
  Report consequential decisions made during implementation, including retained
  legacy behavior, with their rationale and effect. Do not label them agreed
  merely because they are documented or covered by tests.
  Keep design documents about concepts and equations; put API identifiers and
  operational steps in development documentation. Remove stale explanations.
  State a prediction and a counterexample. Remove superseded rules or document
  the exact scope and lifetime of an experiment.
- Check design conformance before interpreting evaluation results. Preserve
  targets, explain per-case changes and report remaining failures by cause.
  Follow the [case classification](docs/evaluation.md#where-a-case-belongs).

## Boundaries

- Keep models independent of inference and technical implementations. Inference
  owns its flow and strategy contracts; implementations provide storage, search
  and caching. Compose defaults only at the package entry point. Treat
  optimization as a technical detail, not a layer. Preserve these dependencies
  with architecture tests, including runtime import-cycle checks.
- Pass objects with named responsibilities across boundaries. Do not distribute
  a computation across injected callbacks. Keep mathematical rules in models;
  orchestration supplies inputs and technical strategies execute the work.

- Keep core independent of text. Grammar, word order, text search and rendering
  belong in language. Keep comparisons in semantic models, shapes and slots in
  relational models, alternatives and evidence weights in possibility models,
  branch-local facts in memory and execution in inference.
- Never combine facts from incompatible interpretations. Store concept
  coordinates sparsely. Omitted coordinates contribute zero overlap. Keep
  missing observations distinct from explicit constraints. Do not infer identity
  from similarity or describe uncalibrated scores as probabilities.
- Isolate indexing, memoization, pruning and vectorization from model rules.
  Check optimized results against small reference cases, including alternatives
  and weights.

## Code and delivery

- Verify the source and test layout against the development layout table before
  reporting an architectural change complete. Keep ports separate from their
  implementations and verify language-model boundaries as well as core layers.
- Keep one responsibility per concept. Reuse existing concepts before adding
  abstractions. Name types and operations for their purpose.
- Prefix private helpers and implementation modules with `_`. Give public
  types domain names. Export through package facades with `__all__` and use
  those facades across packages. Direct entry points such as `cli.py` stay public.
- Use unit tests for rules and integration tests across boundaries. Establish
  rule-test premises with explicit concepts, operations and worlds, not dialogue
  exploration. Keep representative normal-path and search-quality tests when
  splitting broad tests. Make premises clear locally; preserve each assertion
  at its proper boundary. Write repository content, commits and PRs in English.
- Keep generated measurements and traces in ignored `reports/` or CI artifacts;
  version handwritten inputs, reusable measurement tools and concise findings.
- Run `uv run pytest` and `uv run ruff check .` before delivery.
