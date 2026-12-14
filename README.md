# slang

Experimental CPU-oriented language inference with explicit semantic, temporal
and possibility spaces. Knowledge is editable and score contributions are
inspectable. The engine estimates concepts at unobserved time positions using
abstract temporal associations and multiscale context. It does not select a
sentence schema, execute world-specific rules, or retrieve stored answers.

Requires Python 3.11+ and uv.

```sh
uv sync
uv run slang examples/minimal-world/knowledge.json --trace
uv run slang datasets/spatial-world --trace
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.generalization --report reports/generalization.json
uv run ruff check .
uv run pytest
```

The minimal example contains no concrete dialogue/answer pairs. Its separate
evaluation fixture tests location-related continuations from a few abstract
temporal associations. The spatial-world fixture retains the earlier gold
outputs for diagnostic comparison. These are research experiments, not
evidence of general language understanding.

See [research direction](docs/research-direction.md),
[semantic model](docs/semantic-model.md), [architecture](docs/architecture.md),
[multiscale inference](docs/multiscale-inference.md) and [evaluation](docs/evaluation.md).
