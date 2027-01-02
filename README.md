# slang

An experimental CPU inference engine with editable concepts, relational
shapes and branch-local memory. The language package maps text to possible
interpretations and renders answers.

The research question is how far explicit rules and editable knowledge can
carry context-sensitive inference on a CPU. The bundled worlds test a small
set of behaviors. General language understanding remains an open goal.

Requires Python 3.11+ and uv.

```sh
uv sync
uv run slang examples/minimal-world/knowledge.json --trace
uv run slang datasets/spatial-world --trace
uv run ruff check .
uv run pytest
uv run python -m evals.measure
```

Try `ball at kitchen` followed by `ball where?` in the spatial world.
A successful statement is silent, even if multiple interpretations survive.
A question returns the leading evaluated answer; tied different answers or a
leading unknown leave it unanswered. Use `--trace` to inspect alternatives.

## Documentation

- [Conceptual model](docs/conceptual-model.md) explains what an observation
  means and which facts can be shared across interpretations.
- [Terminology](docs/terminology.md) records agreed domain terms.
- [Possibility evaluation](docs/possibility-evaluation.md) specifies relation/meaning separation,
  raw weight equations, normalization and search budgets.
- [Architecture](docs/architecture.md) shows package dependencies, the
  boundary between rules and execution strategies.
- [Incremental understanding](docs/incremental-understanding.md) explains prefix
  weights, pending operands and revision of provisional interpretations.
- [Development](docs/development.md) gives public APIs and execution contracts.
- [Dataset](docs/dataset.md) follows a word from the lexicon to a memory update.
- [Semantic operations](docs/semantic-operations.md) gives the four operator equations and branching examples.
- [Scoring](docs/scoring.md) explains comparisons, weights and answer ranking.
- [Evaluation](docs/evaluation.md) distinguishes regression checks, challenge
  cases and frozen comparisons.
- [WordNet](docs/wordnet.md) covers vocabulary import and full evaluation.
- [Research direction](docs/research-direction.md) maps hypotheses to current evidence and gaps.
- [Research method](docs/research-method.md) explains how to test a change and report failures.
