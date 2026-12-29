# Testing and evaluation

Ruff and pytest are required checks. Unit tests verify individual rules.
Integration tests cover the guarantees of the combined system, including
ambiguous inputs. For example, a published statement is accepted silently
even when multiple branches remain. A tie between distinct values or a leading
unknown yields the unknown response. Numeric assertions use explicit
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
above to inspect each split independently. Each case starts with fresh
memory. The engine receives only the input text.
CI uploads JSON reports without accuracy thresholds. Invalid evaluation data
and execution errors still fail the job.

- `evaluation/inference/en` contains dialogues and semantic targets.
  `accept` checks a successful statement, `retain` additionally requires
  publication of alternatives, `reject` requires abstention or an unknown
  input without publication, and `unknown` checks an unresolved answer to
  a recognized question. A specified `answer_concept` tests the agreed
  value before rendering. Retired color syntax is excluded.
- `reports/inference.json` separates these outcomes from rank. Query scores
  use the strongest candidate for each value, including unknown.
  Subject targets use the strongest world supporting the fact for each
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

The partial-description challenges preserve two former integration-test targets:
retrieving a cup with an unobserved `light` modifier, and retrieving a blue cup
with `not red`. Those preferred answers require contextual or color information
beyond exact agreement. Integration tests retain the known and unanswered
alternatives without imposing that ranking.

Arithmetic, attribute availability and accumulated evidence use bound subjects
in unit tests. They do not assert that a description resolves to that subject.
Meaning comparisons use calibrated inheritance links and explicit attributes.

The two mouse-color dialogues with a negated color retain both known and
unanswered candidates. Their ranks are recorded in the reference challenge
probes. The ball/destination dialogue checks destination preservation and
answers while retaining lower-ranked interpretations. These cases do not
require ambiguous memory to collapse to one path.

## Comparing revisions

Use the [research method](research-method.md) to define the expected change.
Run the same command in each checkout with an absolute report path outside
both trees. For example, set `RESULTS` to a shared absolute directory and run
the following in each clean checkout.

```sh
export RESULTS="${TMPDIR:-/tmp}/slang-comparison"
uv sync --locked
uv run --locked python -m evals.measure --reports "$RESULTS/$(git rev-parse HEAD)"
```

Keep the dataset, targets, split, interpreter and dependency versions fixed
for a model comparison. Record any unavoidable differences. Pair inference
records by case ID and turn. Check input text and target first. Report added,
removed and changed cases separately. Compare publication, alternatives,
match status, rank, ties, margin, weight and unanswered mass where available.
Inspect the individual comparisons when scores change or unchanged totals
could conceal a different mechanism. Compare generation on the same eligible
turns and report changes to eligibility. Measure timing separately.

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
changes and individual paths in `reports/diagnostics.json`. Frozen targets
remain visible even when a capability changes.

## Performance probes

Run `uv run python -m evals.performance` on both revisions in the same
environment. Medians cover five calls. Peak Python allocations are measured
in a separate call. The ambiguous input includes repeated lexical choices.
The report checks the full reading count after timing the normal turn.
Timing is diagnostic and is never used as an accuracy threshold.

## Open-concept inference

The unit and integration suite now checks empty concept registration, inferred
fields, branch isolation, repeated-word alternatives, unchanged grammar rejection,
read-only queries and lexical rendering of new values. Numeric arithmetic tests
bind a concrete subject so they do not depend on excluding a fresh referent.
An absent field contributes the empty vector to the same arithmetic.

Against main `380fdf7`, the unchanged 141-record evaluation has five newly
unmatched records:

| Case and turn | Earlier target | New behavior |
| --- | --- | --- |
| `incompatible-slot-types`, 1 | Reject `blue move to kitchen` | Adds location to a possible blue subject. |
| `rejected-input-does-not-update`, 2 | Reject `dog move to red` | Accepts red as the assigned reference. |
| `rejected-input-does-not-update`, 3 | Keep answering garden | The intervening assignment now makes red the leading location. |
| `unknown-token`, 1 | Reject `zzq move to garden` | Registers an empty description and adds location. |
| `unknown-token`, 2 | Reject `ball move to kitchn` | Registers an empty destination description. |

Acceptance stays 56/56 and alternative retention stays 18/18. Answer targets
change from 37/42 to 36/42; rejection targets from 8/12 to 4/12. The targets
remain intact to show the change from the earlier closed-vocabulary rules.
No semantic score, reference prior or data definition was tuned for these cases.

The new empty-description cases assert that known and unanswered candidates
survive, not that an uncalibrated description uniquely identifies an individual.
See [unknown concepts](conceptual-model.md#unknown-concepts) for this limit.

## Parent inference and reuse

The parent-inference tests start with an unrecognized word. After
`unseen move to kitchen`, its branch-local parent is either `physical_object`,
`location`, or unmatched. `unseen where` returns kitchen. After
`unseen is red`, the eligible existing parent is `physical_object`; the
unmatched possibility and separate-individual interpretation remain.
Both `unseen where` and `unseen what-color` retrieve the acquired values.

Unit tests independently cover inherited ownership, incomparable broadest
parents, value agreement through the existing comparison, separation of parent
hypotheses and observed facts, cache equivalence, and world-local scoring when
a question has multiple possible axes. CLI traces distinguish parent metadata
from attribute and presence entries.

Against #122, the 141-record evaluation keeps the same acceptance, answer,
rejection and rank outcomes. The first unknown-token statement now reports
multiple possibilities because it retains parent hypotheses. No dataset
expectations or scales were changed for this experiment.

### Additional examples and distractor parents

`tests/integration/test_parent_learning.py` extends the test vocabulary with
categories owning weight or brightness, plus partial owners and a more specific
child whose weight value exactly matches the observation. Production definitions,
relative scales and scoring are unchanged.

| Examples | Eligible existing parents |
| --- | --- |
| `unseen move to kitchen` | physical_object, location |
| Then `unseen is red` | physical_object |
| Then `unseen is lightweight` | weighable_object |
| Alternatively, `unseen is light` | weighable_object in the weight reading; luminous_object in the brightness reading |

Every stage also retains the unmatched hypothesis. The location-plus-weight
and color-plus-weight distractors each lack a required axis and are excluded.
The exact-valued specific child is excluded because its ancestor already owns
all required axes. Reference and cached execution agree. Three orders of the
unambiguous examples end with the same eligible parent and retrieve kitchen
and red; branch weights are not asserted to be order-independent. Another
color example alone does not imply ownership of another attribute.

A separate case uses the original dataset, which has no parent owning location,
color and weight together. It retains the observed values and the unmatched
hypothesis instead of selecting a partial owner. Answer candidates survive;
this case does not establish successful answer selection without a suitable
parent. The ambiguous light example additionally checks that weight and
brightness observations never combine across incompatible readings.
