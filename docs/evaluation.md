# Structured knowledge and evaluation

Each world defines concepts, a lexicon, shapes, operations, bindings and
an unknown response. The minimal example stores them in one JSON file.
The spatial world splits concepts and lexicon entries into directories and
uses one JSON file per remaining section. Its manifest declares the
unknown response. Cases are separate from model data.

## Commands

```sh
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.generalization --report reports/generalization.json
uv run python -m evals.diagnostics
```

The first two commands run independent dialogues with fresh memory for
each case. Review exact text, silence, unknown responses and explicit
answer concepts separately. A correct one-word value can fail a full
sentence target. The negative statement in the frozen set still expects
unknown although the engine now supports set difference.

The frozen set retains the old `ball color blue` replacement target.
The standalone predicate was retired. The integration suite verifies
that an unrecognized word cannot replace an existing color.

Removing semantic slot gates also admits implausible movements and
leaves both the object and event senses of `ball` available. Run
`uv run pytest --runxfail` to see the four failing assertions for
movement of a bedroom, movement of a color noun (two configurations)
and the ambiguous ball. Strict expected failures flag a recovered target
until its marker is removed. The diagnostic incompatible cases and the
frozen dialogues retain their original targets.

The report counts complete interpretations, committed attribute updates
and unresolved executions. Each failed turn records the actual concepts,
termination and published changes. Use the CLI with `--trace` to inspect
comparisons, conflicts and effects.

## Generalization and diagnostics

The generator extends the minimal vocabulary, keeps existing bindings and
excludes the development dialogues. The matched subset runs with two
vocabulary sizes to isolate the cost of unused concepts. Timings include
turn execution and rendering. Setup is reported separately.

Diagnostics cover reversed prepositions, missing destinations, departure
after arrival, ambiguous senses and incompatible arguments. They record
changes and pending groups in `reports/diagnostics.json`. Frozen targets
remain visible even when a capability changes.

## Performance probes

Run `uv run python -m evals.performance` on both revisions in the same
environment. Medians cover five calls. Peak Python allocations are measured
in a separate call. The ambiguous input includes repeated lexical choices.
The report checks the full reading count after timing the normal turn.
Timing is diagnostic and is never used as an accuracy threshold.
