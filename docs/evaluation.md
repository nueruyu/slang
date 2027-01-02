# Testing and evaluation

Historical result tables below describe their recorded revisions, not the
current weighting rules. Use the commands here to measure the current revision;
see [possibility evaluation](possibility-evaluation.md) for its contract.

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

## Test boundaries

Test semantic arithmetic, concept selection, evidence weights and memory isolation
with explicit concepts, interpretations and initial worlds. Do not build these
premises through a dialogue: that also tests language search and can multiply
unrelated possibilities before reaching the assertion.

Test language bindings separately by checking the operations produced from a
short phrase. Keep representative end-to-end cases for normal execution,
incremental execution, budgets, learning and subsequent reuse. Search quality
requires the real search path; replacing it with fixed interpretations would
remove the behavior being tested.

When splitting a dialogue test, preserve each rule and its expected values at the
appropriate boundary. Keep syntax-specific assertions in language tests, and move
operation assertions to core tests. An alias binding, replay detection and query
immutability need separate checks rather than one accumulating dialogue. Test
placement follows the executed boundary, not the name of the assertion.

Compare runtime with the same request budget and hash seed. Report remaining
failures separately from timing changes; reducing test scope is not a fix for an
inference failure.

## Test premises

Operation and grammar tests may fix the lexical interpretation explicitly.
They must select it from declared meanings, not from the answer or its score,
and retain all operator outcomes within that interpretation. End-to-end
recognition tests continue to include new-concept and inferred-attribute
alternatives. A fixed interpretation is not evidence that an unrestricted
request will prefer it.

Memory-isolation fixtures establish their initial facts in the same world.
Separate ambiguous sentences cannot establish that every world contains every
fact. Query immutability is checked against the same query before the tested
input, independently of which answer currently leads.

Packing equivalence uses small, fully completed searches on both sides. The
reference includes dynamic definitions and address metadata, not just static
concepts. Assert completion before comparing worlds, raw weights and evidence;
a budgeted subset is not an exhaustive oracle. Budgeted answer-quality tests
retain their budgets and targets separately.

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

The unique-answer targets are preserved. At baseline 9ac3999, four assertions
failed: position → color → weight (reference and cached memory), position → color
→ ambiguous light, and color → weight → position. Input-factor scoring restores
kitchen and red in these cases. Weight → position → color also retrieves both.
All five same/different-individual assignments remain, including a location-only
individual alongside a red lightweight individual, and three separate individuals.

| Example order (test vocabulary) | Maximum kitchen weight | Maximum unanswered weight | Output |
| --- | ---: | ---: | --- |
| Position, color, weight | 0.002367999 | 0.000943693 | kitchen |
| Color, weight, position | 0.000434712 | 0.000069040 | kitchen |
| Weight, position, color | 0.002894229 | 0.001153405 | kitchen |

Weights are normalized within each run, not comparable in magnitude across rows.
These examples do not establish a uniquely correct parent or individual identity.
The production dataset has no owner of all three fields; its retention test keeps
known and unanswered candidates without asserting a unique result.

### Joint input-factor regression

The earlier parent score compared each individual's accumulated fields and summed
the contributions. For weighable_object, one individual contributed 0.555556,
whereas a position/color individual plus a weight individual contributed
0.608891 + 0.582975 = 1.191866. This rewarded splitting the same observations.
That score and its delta-update variant are removed.

The new world score uses each input once. Parent replacement reevaluates these
factors under the proposed inheritance, retaining the original confidence,
preceding facts and eligible references. Past factors are replaced, not added
again. Unit tests verify the five exact-match assignment weights 361:19:19:19:1,
confidence preservation, reference/cached parity, duplicate observation IDs,
no-op inputs, frozen pre-input facts, dynamic-address lifetime, and an axis that
becomes comparable after inheritance changes. A bare write without semantic
comparisons does not invent parent evidence.

A changed parent cannot add later individuals or attributes to an earlier input.
Known immutable comparisons retain their numeric factors without keeping dead
addresses alive. The static vocabulary and 141-record evaluation targets were
not edited. The current raw-product formula is in
[world weights](scoring.md#world-weights).

### Unknown-scale comparison checks

Unit tests cover root self-comparison, borrowing one- and multi-bit information
in both directions, signed and fractional values, known unit scales, absent and
unset values, irrelevant fields, formed/vector equivalence and read-only scale
resolution. Known-scale comparison expectations are retained. An uncalibrated
ancestor is charged once rather than again for each repeated path component.

The 141-record evaluation retains the previous acceptance, answer, rejection and
ranking outcomes (56/56 accepted, 18/18 retained, 36/42 answered, 46/53 uniquely
first-ranked targets). This existing evaluation does not include the third-example
learning examples described above.
