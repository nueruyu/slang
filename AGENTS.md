# Agent instructions

## Model changes

- Read the [conceptual model](docs/conceptual-model.md), [research direction](docs/research-direction.md)
  and [architecture](docs/architecture.md). Follow the [research method](docs/research-method.md).
- Use the [agreed terminology](docs/terminology.md). Keep the
  [agreed execution design](docs/possibility-evaluation.md) distinct from current
  behavior; align implementation names with domain meanings, not the reverse.
- Preserve agreed principles. Fix implementation mismatches directly. Surface
  changes to a principle or a genuinely unresolved tradeoff before adopting it.
  Keep experimental formulas and implementation conveniences out of the domain model.
- Keep axes, observations and contributions inspectable. Express behavior
  through general operations. Never encode a target answer, fixed sentence
  schema, word-specific branch or compensating score in code or data.
- Before changing a rule, state a prediction and a counterexample. Capture
  the baseline and test the smallest operation first. Trace every caller,
  including optimized paths. Remove superseded rules or document the exact
  scope and lifetime of an experiment.
- Check design conformance before interpreting evaluation results. Preserve
  targets, explain per-case changes and report remaining failures by cause.
  Follow the [case classification](docs/evaluation.md#where-a-case-belongs).

## Boundaries

- Keep core independent of text. Grammar, word order, text search and rendering
  belong in language. Keep comparisons in semantic, shapes and slots in
  relational, alternatives in possibility, evidence integration in scoring,
  branch-local facts in memory and execution in inference.
- Never combine facts from incompatible interpretations. Store concept
  coordinates sparsely. Omitted coordinates contribute zero overlap. Keep
  missing observations distinct from explicit constraints. Do not infer identity
  from similarity or describe uncalibrated scores as probabilities.
- Isolate indexing, memoization, pruning and vectorization from model rules.
  Check optimized results against small reference cases, including alternatives
  and weights.

## Code and delivery

- Keep one responsibility per concept. Reuse existing concepts before adding
  abstractions. Name types and operations for their purpose.
- Prefix private helpers and implementation modules with `_`. Give public
  types domain names. Export through package facades with `__all__` and use
  those facades across packages. Direct entry points such as `cli.py` stay public.
- Use unit tests for rules and integration tests across boundaries. Make test
  premises clear locally. Write repository content, commits and PRs in English.
- Run `uv run pytest` and `uv run ruff check .` before delivery.
