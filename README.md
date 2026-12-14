# slang

Experimental CPU-oriented language inference with explicit semantic axes, temporal
context, and possibility resolution. Knowledge and score contributions are editable
and inspectable. The engine predicts successive concepts from observed continuations;
it does not select a predefined sentence schema or execute world-specific rules.

## Run

Requires Python 3.11+ and uv.

```sh
uv sync
uv run slang examples/minimal-world/knowledge.json --trace
uv run slang datasets/spatial-world --trace
uv run python -m evals.run datasets/spatial-world
uv run ruff check .
uv run pytest
```

The minimal example demonstrates continuation retrieval from a few observed
dialogues. The larger fixture supplies separate knowledge and evaluation cases.
Results are not guaranteed to be correct: output prediction and generalization
are research questions. See [research direction](docs/research-direction.md),
[semantic model](docs/semantic-model.md), [architecture](docs/architecture.md),
[multiscale inference](docs/multiscale-inference.md) and
[evaluation](docs/evaluation.md).
