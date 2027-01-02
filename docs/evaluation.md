# Testing and evaluation

Use the commands here to measure a revision;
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
Generated historical summaries and diagnostics are available in Git history,
not stored alongside these handwritten targets.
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

Use the [performance commands](development.md#performance-checks) to distinguish
leading-answer latency, prefix quality, work budgets and exhaustive completion.
Measure allocations separately from ordinary elapsed time. Timing is diagnostic
and is never an accuracy threshold. Generated results belong in `reports/`.

## Learning and comparison coverage

Core tests cover empty concept registration, inferred attributes, parent
eligibility, branch isolation, query immutability and known/unknown scales.
Arithmetic checks bind explicit subjects; language tests verify interpretation
and rendering separately.

Parent eligibility tests distinguish partial owners, incomparable owners and
redundant descendants. Evidence tests check joint assignment weights, confidence,
duplicate observation IDs, frozen input facts and parent changes without scoring
an observation twice. Static definitions and incompatible worlds remain separate.
See [world weights](scoring.md#world-weights) for the equations.

Integration cases retain their targets for learning and subsequent reuse,
including successive position, color and weight observations and ambiguous
modifiers. Retaining alternatives does not establish a unique parent or individual
identity. These cases can fail under bounded search; run the suite to determine
the outcome at a particular revision rather than relying on historical counts.

Comparison tests include both operand orders, missing and unset values, signed
and fractional values, irrelevant fields, and equivalent formed and vector
representations. Uncalibrated scales borrow information without mutating the
concept definitions or counting an ancestor repeatedly.

### Isolating learning and grammar rules

Explicit-observation tests complete a small search before asserting all five
individual assignments, partial parent hypotheses, evidence counts and separation
of alternative attributes. Ordinary three-example dialogues retain their parent
and answer targets under the request budget; incomplete learning is still a
quality failure, not a reason to lower those targets.

Missing-destination tests fix the declared lexical reading when inspecting the
slot's empty-value effect. A separate core test distinguishes an explicit empty
update from no operation. Unrestricted recognition can instead treat several
words as a new concept; that is not evidence that the declared movement rule
cleared the original subject.
