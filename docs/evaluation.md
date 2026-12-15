# Structured knowledge and evaluation

The editable spatial-world knowledge directory contains:

```text
datasets/spatial-world/
  knowledge.json
  axes/
  concepts/
  lexicon/
  temporal/                      # arrays of abstract temporal associations
    dialogue.json
    communication.json
    neighborhood.json
  composition_projection.json    # optional
  cases/
    development/
    challenge/
```

The loader also accepts a single JSON file with a temporal_patterns array.
Fragments are loaded recursively in sorted path order; duplicate map IDs,
pattern IDs, JSON keys and unknown semantic axes are errors. The old concrete
dialogue background format is removed. Case data is not part of knowledge.

A temporal pattern defines before/after vectors, semantic depth, minimum
and maximum distance, weight, and optionally shared_axes. All values are
authored provisional coefficients, not learned statistics. Each pattern
uses the same numerical evaluation and can be edited independently of code.
The three-space representation is not a fixed sentence template.

Run the five minimal-world cases (new short-answer fixture) and the previous
spatial-world benchmark (103 unchanged expected outputs):

```sh
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.run datasets/spatial-world --split challenge --window-size 8
```

Each case starts with empty memory. The evaluator reports exact output accuracy,
silent/unknown/answer counts, per-tag scores, latency, generation termination,
retrieved candidate and evaluated group counts, and individual failures.
The old fixture may reject a semantically correct shorter answer: do not
compare its exact-string accuracy directly with the new minimal fixture.
No gold answers are inserted into temporal knowledge. These authored examples
do not constitute a statistical training/test split or a scalability benchmark.
