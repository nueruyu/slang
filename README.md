# slang

An experimental, CPU-oriented language and reasoning engine with explicit,
editable semantic representations and inspectable inference.

See [research direction](docs/research-direction.md),
[semantic model](docs/semantic-model.md), [initial experiment](docs/initial-experiment.md)
and [architecture](docs/architecture.md).

## Run the initial experiment

Requires Python 3.11+ and uv.

```sh
uv sync
uv run slang examples/minimal-world/knowledge.json --trace
```

```text
> ball where?
unknown
> ball move to a
> ball move from a to b
> ball where?
ball at b
```

Use Ctrl-D or Ctrl-C to exit. Without `--trace`, only answers are printed.
The JSON model defines vocabulary, axes, composition preferences and memory
rules. This is an exhaustive-search baseline, not a trained language model.

```sh
uv run ruff check .
uv run pytest
```
