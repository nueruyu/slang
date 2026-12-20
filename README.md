# slang

An experimental CPU inference engine with editable concepts, relational
shapes and branch-local memory. The language package maps text to possible
interpretations and renders answers.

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
A question needs an agreed answer. Use `--trace` to inspect alternatives.

## Documentation

- [Conceptual model](docs/conceptual-model.md) explains what an observation
  means and which facts can be shared across interpretations.
- [Architecture](docs/architecture.md) shows package dependencies, the
  non-text API and the boundary between rules and optimizations.
- [Dataset](docs/dataset.md) follows a word from the lexicon to a memory update.
- [Scoring](docs/scoring.md) explains comparisons, weights and answer ranking.
- [Evaluation](docs/evaluation.md) distinguishes regression checks, challenge
  cases and frozen comparisons.
- [WordNet](docs/wordnet.md) covers vocabulary import and full evaluation.
- [Research direction](docs/research-direction.md) lists hypotheses and open questions.
