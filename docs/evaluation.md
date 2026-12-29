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

The empty-description cases preserve known and unanswered alternatives. The
unknown-scale tests below additionally verify successful reuse; they do not
establish unique individual identity. See [unknown concepts](conceptual-model.md#unknown-concepts).

## Parent inference and reuse

The tests start with an unrecognized word. Position and then color can be learned
and retrieved with both reference and cached memory. A core-only example also
learns and reuses two attributes with no possible parent in the vocabulary. The
static description stays empty, and fresh-individual alternatives remain.

Parent eligibility now retains partial explanations. Unit tests distinguish a
position-only ancestor, a position-and-color child, incomparable owners, a
redundant descendant, and a concept owning none of the observed axes. Integration
tests verify that observed fields stay in their own worlds, guessed attributes
do not count as new observations, and reference caches use local parent choices.

### Additional examples and distractor parents

The test-only vocabulary adds weight/brightness owners and an unnecessarily
specific exact-valued child. Position → color → weight retains physical_object,
location, weighable_object, weighable_location and colored_weight as separate
possibilities, alongside other partial owners and the unmatched hypothesis.
The specific_weighable child is excluded because its ancestor explains the same
observed axes. Ambiguous light readings keep observed weight and brightness apart.
No production definition or evaluation target is changed.

The unique-answer targets are preserved. Four integration assertions currently
fail: position → color → weight (reference and cached memory), position → color
→ ambiguous light, and color → weight → position. The last was previously
answered and is a new ranking regression after correcting parent evidence.
Weight → position → color still retrieves kitchen and red. Observations and
answer candidates remain on their own worlds; no target was changed.

| Example order (test vocabulary) | Maximum kitchen weight | Maximum unanswered weight | Output |
| --- | ---: | ---: | --- |
| Position, color, weight | 0.002792190 | 0.002792190 | unknown |
| Color, weight, position | 0.000340100 | 0.000340100 | unknown |
| Weight, position, color | 0.002507892 | 0.001439825 | kitchen |

Weights are normalized within each run, not comparable in magnitude across rows.
In the tied cases an individual with the requested property and another without
it both match the description. The unanswered result is therefore not just the
small explicit no-match alternative. Partial parents and the unmatched possibility
remain available. The production dataset has no owner of all three fields; its
retention test keeps both known and unanswered candidates without asserting a
unique result.

### Parent-evidence update regression

Revision 943daf7 evaluated only the individual updated in the current input and
added its complete comparison again. The corrected implementation evaluates every
visible example separately and applies only the confidence-weighted difference
from the previous parent's evaluation (see scoring.md).

With a fixed individual and parent, two attributes a and b gave total parent
gains 0.833333 for a→b and 0.583333 for b→a. Both now give 0.333333. Unit tests
also cover parent replacement, an unchanged individual's observations, repeated
unchanged input, changed values without new parent forks, and input confidence.

The remaining ranking limitation is distinct from recounting old evidence.
For the test parent weighable_object, a single individual with position, color
and weight contributes 0.555556. Two separate examples contribute 0.608891
(position/color) + 0.582975 (weight) = 1.191866. The current sum of distinct
whole-example comparisons therefore favors that split in parent evaluation.
This aggregation is unchanged; do not silently replace it with an average,
per-field comparison or pooled individual values to recover the desired answer.
The corrected parent contribution alone is order-independent for a fixed final
assignment at constant confidence. Full interpretation weights also include
comparisons under intermediate parent hypotheses and reference choices.

### Unknown-scale comparison checks

Unit tests cover root self-comparison, borrowing one- and multi-bit information
in both directions, signed and fractional values, known unit scales, absent and
unset values, irrelevant fields, formed/vector equivalence and read-only scale
resolution. Known-scale comparison expectations are retained. An uncalibrated
ancestor is charged once rather than again for each repeated path component.

The 141-record evaluation retains the previous acceptance, answer, rejection and
ranking outcomes (56/56 accepted, 18/18 retained, 36/42 answered, 46/53 uniquely
first-ranked targets). This existing evaluation does not include the third-example
ranking regressions described above.
