# Testing and evaluation

Ruff and pytest are required checks. Unit tests verify individual rules.
Integration tests cover the guarantees of the combined system, including
ambiguous inputs. For example, a published statement is accepted silently
even when multiple branches remain. A question without an agreed answer
still renders the unknown response. Numeric assertions use explicit
evidence fixtures. A real-world intuition about the best interpretation
belongs in the evaluation dataset.

## Where a case belongs

| Destination | Criterion | Example |
| --- | --- | --- |
| pytest | A rule must hold for every valid implementation under the stated premises | Incompatible branches cannot exchange facts, even for an ambiguous input |
| `development` | The supplied data and dialogue specify a direct behavior to measure | Ask for a cup's location after an explicit assignment |
| `challenge` | A preferred reading depends on context, background knowledge, grammar or role plausibility | Decide which sense of “crane” is likely in a wetland |
| `legacy` | Preserve an earlier target for comparison | Replay the original wording or silence expectation |

Classify by the evidence needed to justify the target, independently of
whether the engine currently passes. One input can justify a regression
test for retaining alternatives and a challenge case for ranking them.
Keep the two claims separate. Use a probe when there is no defensible
single answer.

## Current measurements

```sh
uv run python -m evals.measure
uv run python -m evals.measure --split development --reports reports/development
uv run python -m evals.measure --split challenge --reports reports/challenge
```

The default run combines both splits. Use the separate report directories
above to inspect each split independently. Each case starts with fresh memory. The engine receives only the input text.
CI uploads JSON reports without accuracy thresholds. Invalid evaluation data
and execution errors still fail the job.

- `evaluation/inference/en` contains dialogues and semantic targets.
  `accept` checks a successful statement, `retain` additionally requires
  publication of alternatives, `reject` requires abstention or an unknown
  input without publication, and `unknown` checks an unresolved answer to
  a recognized question. A specified `answer_concept` tests the agreed
  address by its single direct label before rendering. Retired color syntax is excluded.
- `reports/inference.json` separates these outcomes from rank. Query scores
  aggregate mass by answer label, including unanswered mass as a competitor.
  For a subject target, marginalize the current fact across branches for each
  vocabulary subject. Multiple simultaneous facts can have support.
  Rank is one plus the number of strictly stronger candidates. Missing targets
  have no rank. Tied leaders do not count as unique first. Margin is target
  weight minus the strongest competing weight. A `probe` tracks one candidate
  across contexts and can specify a baseline case for the same question.
  These probes do not assert a correct answer or contribute to rank accuracy.
  Weights are relative and uncalibrated. Timings cover inference only. Peak
  Python allocations cover a separate replay of the suite including loading.
- `evaluation/generation/en` links reference sentences to case IDs and
  one-based turn numbers. `reports/generation.json` measures exact output
  only when the semantic answer was correct. Other references are reported
  as skipped. The current renderer returns lexical values. This metric does
  not judge paraphrases.

## Frozen comparison

```sh
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.generalization --report reports/generalization.json
uv run python -m evals.diagnostics
```

The [minimal world](../examples/minimal-world/knowledge.json) is a portable
single-file fixture. Its five cases cover destination assignment, origin
and destination roles, independent objects, repeated updates and missing
knowledge. To explore it interactively, run
`uv run slang examples/minimal-world/knowledge.json --trace`.

The spatial replay reads unchanged targets from `evaluation/legacy/language/en`.
The legacy directory also holds the pre-split result summary and diagnostics.
The old suite mixes answer wording, silence and uncertainty. It includes the
retired color predicate, a negative statement now supported, and conflicting
response expectations for accepted ambiguous statements. Compare changes
by category. The historical diagnostics still measure the old text policy.
The current inference suite records both movement rejection cases and a
follow-up query about the room. No rejection rule is imposed by the tests.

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

## Reference experiment

```sh
uv run python -m evals.references
uv run python -m evals.references --split development --report reports/dev-references.json
uv run python -m evals.references --split challenge --report reports/challenge-references.json
```

Replay the same cases twice. The spatial world uses open nouns by default,
including operands. The fixed control disables introduction for this shape
(`--shape noun` by default). The open run also enables introduction for
unmarked uses. Both keep explicit references. Tests that require a fixed
subject or inspect vocabulary addresses use the fixed control explicitly.
Only turns with `answer_concept` contribute to this report.

The diagnostics command also replays [operand probes](../datasets/spatial-world/evaluation/operand-probes.json)
on the unmodified spatial world. These track earlier dialogue expectations
independently of the fixed control. They do not change the frozen suite.
A location is itself an operand. It can compete with the subject on a
later query and contribute an unknown answer even if the intended
destination ranks first.

- `exact_id` retains the original vocabulary-ID check.
- `agreed_address_with_label` requires a single resolved answer with the
  expected vocabulary ID or one dynamic address with that sole direct label.
- `label_consensus` also accepts agreement on the label across different
  candidate addresses. This diagnostic cannot authorize a rendered answer.
- `label_unique_first` counts unique leaders after summing candidate mass
  by label. Unknowns, sets and unlabelled answers compete as unmatched mass.

The renderer can name a resolved address with a single lexicalized label.
The core still returns the original address. These measurements do not
establish the identity of the subject or change the generation benchmark.
