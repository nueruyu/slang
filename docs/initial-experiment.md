# Initial experiment

The minimal world defines explicit properties of objects, locations and
communication, with a small set of shapes and operations.
No concrete input/output dialogue is stored as knowledge. The evaluation
cases are separate data, never read by inference.

```sh
uv run slang examples/minimal-world/knowledge.json --trace
uv run python -m evals.run examples/minimal-world/knowledge.json
```

The five cases check destination assignment, origin and destination
roles, independent objects, repeated updates and missing knowledge.
The frozen cases are distinct from the generated generalization suite.
