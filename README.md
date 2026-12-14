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
rules. Exhaustive search remains the reference strategy. The experimental LOD
strategy groups projected semantic vectors and refines only retained combinations:

```sh
uv run slang examples/minimal-world/knowledge.json --search lod --trace
uv run python examples/lod_benchmark.py
```

See [semantic LOD search](docs/lod-search.md) for the original group search.
The newer experimental strategy combines semantic, temporal and possibility
resolution with local NumPy operations and indexed background evidence:

```sh
uv run slang examples/minimal-world/knowledge.json --search multiscale --trace
uv run python examples/lod_benchmark.py --words 32 --beam-width 4
```

See [multiscale inference](docs/multiscale-inference.md) for the model, traces,
complexity assumptions and limitations. The exhaustive strategy is still the default.

## Structured evaluation dataset

```sh
uv run slang datasets/spatial-world --search multiscale --trace
uv run python -m evals.run datasets/spatial-world
```

The spatial-world fixture separates axes, concepts, lexical senses,
composition rules, background knowledge and labeled evaluation cases.
See [structured knowledge and evaluation](docs/evaluation.md) for the
directory format and interpretation of the metrics.

```sh
uv run ruff check .
uv run pytest
```
