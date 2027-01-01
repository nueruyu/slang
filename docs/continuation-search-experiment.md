# Continuation search experiment

This page records the earlier continuation-only trial. The ordinary runtime now
uses semantic prefix feedback; see [production validation](production-feedback.md).
The measurements below describe the recorded trial, not the current default.

This opt-in experiment changes work order, not meanings or weights. The normal
engine remains the baseline. Run both with identical vocabulary, preceding
facts, input, polling and process settings.

## Rule under test

Prefer extending the current relation in input order. A pending slot may receive
the eventual result of another unfinished relation when their shapes agree.
Fill required operands before declaring a relation complete. An unfinished
operand is not evidence of missing attributes. Once an operand is available,
use the existing relation factors; completed inner factors occur once.

Return a completed interpretation for semantic evaluation before exhausting
other connections. Equal-weight extensions keep the current continuation first.
Retain other connections for later work. Neither spelling, the expected answer,
nor remembered attribute values may guide relation construction.

## Prediction and counterexamples

With a lightweight cup in the kitchen, eight `light` modifiers followed by
`cup where?` should reach a lightweight-cup interpretation sooner than the
current search. Measure the first unambiguously leading kitchen answer and
whether it remains a leader through the observation horizon. A kitchen answer
below an unknown answer does not satisfy the target.

Reverse the declared order of the modifier meanings and change the remembered
property to brightness. These controls distinguish structural improvement from
a favorable equal-weight ordering. Small cases must preserve the same meanings
and raw weights, including alternatives found after an early result.

## Prototype boundary

The opt-in engine lives under evaluation tools. Ordinary, incremental and
budgeted production execution are unchanged. It tests continuation generation
and equal-weight traversal, not a completed global priority scheduler.

- Meanings with the same shape share one connection structure. Concrete
  combinations are selected lazily inside that structure, preserving shared
  operands. The supplied lexical order breaks ties; it is not a semantic score.
- The core relation evaluator, operand factors, semantic evaluator, concept
  selection and answer handling remain unchanged. Finding an existing fitness
  of one establishes the exact maximum for that comparison scope. Otherwise,
  the original candidate scope is prepared before calculating the novelty factor.
- Implicit constructions, multiword concepts and connections that do not grow
  through a connected prefix remain available through deferred chart search.
  Repeated representations of the same formation and context are skipped;
  distinct worldlines and semantic outcomes remain separate.
- Within each concrete combination, the core orders relation outcomes by their
  factors. Global priority among all suspended structural and lexical choices
  has not been implemented. Long runs can still spend too much time inside the
  alternatives of an early lexical choice.

Early drafts postponed attribute-inference alternatives and rebuilt a structure
for each lexical meaning. Both affected the search experiment and were corrected
before the final measurements. No draft timing is used as the final result.

## Measurement

The input is `light light light light light light light light cup where?`.
The initial memory contains one cup in the kitchen, with a red color and either
light weight or brightness. The primary case uses light weight. Memory is
seeded identically for both engines; interpretation of a preceding sentence is
outside this experiment.

Each trial runs in a fresh process with the same vocabulary and facts.
Vocabulary loading and memory initialization are outside the timer. Input
preparation, relation evaluation, semantic evaluation, answer retrieval and
rendering are inside it. Answers are polled every 5 ms with a limit of ten.
The expected answer only measures the result; it never guides exploration or
stops it early. All tied leading answers must denote `kitchen` to meet the
target. Finding `kitchen` somewhere in the returned list is insufficient.

The observation horizon is ten seconds. This is a measurement limit, not a new
runtime budget policy or a claim that search is complete. Successful trials
continue to check whether the answer retains the lead. Each pair uses the same
hash seed, and method order alternates between trials.

| Condition | Trials per method | Current engine: first leading answer | Prototype: first leading answer |
| --- | ---: | --- | --- |
| Lightweight memory, original meaning order | 3 | Not reached within 10 s in all trials | Median 11.1 ms; range 10.8–25.6 ms |
| Lightweight memory, reversed meaning order | 1 | Not reached within 10 s | Not reached within 10 s |
| Brightness memory, original meaning order | 1 | 950.0 ms | Not reached within 10 s |

All three successful prototype trials retain the kitchen answer through ten
seconds. The first evaluated interpretation already supplies the intended
eight-modifier lightweight-cup question. Its relation factor is one, and its
existing-concept factor is 0.95 versus 0.05 for a new concept. These are the
unchanged evaluation rules, not an additional continuation bonus. They are raw
factors, not calibrated answer confidence.

The current engine's primary trials are censored at ten seconds, so an exact
speedup ratio cannot be reported. The two counterexamples are single-trial
controls, sufficient to reject a claim of consistent improvement but not to
estimate their timing distributions.

## Interpretation

Continuation construction reaches the intended modifier structure promptly.
That alone does not solve priority across its possible meanings. A separate
two-second diagnostic evaluated 671–684 readings per condition, but every
reading retained the first declared meaning of the first `light`. Reversing
the vocabulary order changed that meaning from light weight to brightness.
Other combinations and inferred-attribute outcomes under the first choice
were explored before the other outer choice. Both choices remain available;
their work order delays the useful one in the counterexamples.

The experiment therefore supports continuing unfinished relations as a way to
avoid costly preparation before the first useful structure. It does not yet
support replacing production search. Priority among the suspended meanings and
inferred-attribute outcomes still needs to use the existing factors across
choices, instead of exhausting an early choice first. This is a remaining
prototype implementation limitation, not evidence for changing meaning or
weight formulas.

## Reproduction and checks

Run from the repository root:

```sh
uv run python -m evals.bench_continuation --facts docs/experiments/continuation/weight-facts.json --trials 3
uv run python -m evals.bench_continuation --facts docs/experiments/continuation/weight-facts.json --reverse-meanings --trials 1
uv run python -m evals.bench_continuation --facts docs/experiments/continuation/brightness-facts.json --trials 1
```

Raw answer timelines, fixture files, the aggregate summary and the separate
diagnostic are in [experiments/continuation](experiments/continuation/).
The brightness control also records the leading answer's query target and
matching interpretations, including the full eight-modifier cup question.
The baseline is the production code at local revision `3cbce5c`, whose tree
matches PR #125 revision `9fac6ef08d271eae2ea52d0b769904641f799a45`.
The prototype is included in PR #125. Its core and language runtime files are
unchanged by this experiment.

Focused validation passes 38 tests covering pending operands, retained
meanings, shared structures, absence of exhaustive chart preparation before
the first result, and complete small-case equivalence of meanings and raw
weights. The small cases include modification, statements, movement, negation
and unknown concepts. Ruff also passes.

The full suite was also attempted with a 120-second bound and did not finish.
A separate fail-fast run identifies its first failure in the unchanged normal
engine: after `cup is blue`, the `red cup` expression is ordered as an unknown
compound instead of the expected modified cup. The prototype is not used by
that test. No full-suite pass or correction of existing failures is claimed.
