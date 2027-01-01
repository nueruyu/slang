# Incremental semantic feedback experiment

This page records the earlier opt-in trial, before production integration.
Its measurements do not describe the current ordinary runtime. The trial
evaluated available relations and meanings after each observed word and used
those weights to choose subsequent work, without changing final weight equations.
The implementation now lives in core and language; the evaluation tools use
that shared path. See [production validation](production-feedback.md) for the
current status and measurements.

The prediction is that a formed meaning can guide further connections and
lexical choices before the whole input has been interpreted. Contrasting
memories, later source evidence and reversed lexical declaration order test
whether the improvement depends on an initially favorable interpretation.

## Prefix checks

The [provisional expectations](incremental-ranking-examples.md) were written
before this prototype. The test fixtures contain expected meanings separately
from the search. No expected answer, subject or lexical sense enters work
selection.

| Case | Observations and expected progression | Result |
| --- | --- | --- |
| A: `red cup is light` | `red`: target pending; `cup`: red cup; `is`: preserve that target while awaiting a predicate; `light`: both lightweight and brightness statements | Both complete statements enter the upper group. |
| B: `light cup where?` | `light`: pending meanings; `cup`: memory supports its matching property; `where`: location query on that cup; `?`: preserve the answer interpretation | Lightweight memory favors the lightweight interpretation; brightness memory favors brightness. Both lexical orders pass. |
| C: `light cup move from garden to office` | `light`: pending; `cup`: two remembered subjects; `move`, `from`: wait for operands; `garden`: prefer the bright cup already there; `to`: preserve that preference; `office`: complete the movement | The later source changes the earlier subject preference before the destination arrives. |
| D: `unseen move to kitchen` | `unseen`: no invented attributes; `move`, `to`: retain the unknown subject; `kitchen`: supply the destination and allow location inference | The unknown subject remains usable. Kitchen is the destination in the checked interpretation. |
| E: eight `light` words, then `cup where?` | Words 1–8: one pending modifier sequence without an invented noun; word 9: bind cup and prefer matching meanings; word 10: ask its location; `?`: retain it | Both memories and both lexical orders retain the expected interpretations. |
| F: `red blue is light` | `red`: pending; `blue`: retain a new concept for the phrase; `is`: predicate pending; `light`: apply its property to that phrase | The whole-phrase concept survives. This does not establish that it is a real proper name. |

These are six example families in twelve conditions. With a 200 ms work slice
per word, all 82 checks pass. A check requiring an upper interpretation demands
that its raw weight equal the best evaluated weight for that prefix. Several
checks require only retaining an alternative, as specified in the original
expectations; they do not require a unique winning interpretation.

The slice is checked between local expansions, not inside every calculation.
Actual per-word work reached 565 ms. A separate 50 ms-slice run passes 79 of 82
checks: the seven/eight-modifier pending interpretation is not surfaced in time
at three observation points. It is still available and is found with more work.
These are search-latency misses, not a change to the expected meanings. Neither
slice is a proposed universal response-time limit.

The initial draft checked individual pending slots but did not check the whole
modifier sequence. That was insufficient. The corrected checks require every
observed modifier in the same unfinished formation, with no target meaning.
The prototype now retains connections to declared future result shapes and
validates them with the ordinary binding rules when completed. Pending operands
do not receive fabricated semantic values or failed-ownership penalties.

## Inspectable weights

For the formed eight-modifier cup matching memory, the relation factor is 1
and the existing-concept factor is 0.95. Repetition does not multiply the same
concept-selection factor eight times. Prefix previews are replaced as evidence
changes; they are not additional factors in the final answer.

Case C begins with two distinct cups in one world: a lightweight cup in the
kitchen and a bright cup in the garden. Each matching description has a 0.95
concept-selection factor. After `from garden`, their weights are:

| Existing subject | Relation factor | Concept-selection factor | Comparison contribution | Raw weight |
| --- | ---: | ---: | ---: | ---: |
| Bright cup in garden | 1 | 0.95 | 1.50 | 4.257605 |
| Lightweight cup in kitchen | 1 | 0.95 | 0.55 | 1.646590 |

These use the unchanged expression
$W=W_{\mathrm{prev}}LRQ\exp(cC)$. The source comparison contributes 1 versus
0.05. Both also retain an existing 0.5 contribution from the route construction;
the trial has not removed or retuned that production comparison. Completing
`to office` adds another common 0.5 construction contribution. The source
preference survives; office is supplied as an update, not required as a preceding
fact. These raw factors are not calibrated probabilities.

## Time to a useful leading answer

The latency input is `light light light light light light light light cup where?`.
Its initial memory is seeded identically for both methods: one red cup in the
kitchen, with either light weight or brightness. Parsing a preceding statement
is outside this measurement.

The target is not merely a kitchen value somewhere in the results. All tied
leading answers must be kitchen, and a contributing leading interpretation must
use all eight words as the intended modifiers of cup. The measurement records
that formation and its target. Expected values only inspect results; they do
not change exploration or stop it early.

Each paired trial runs in a fresh process with hash seed 0, a 5 ms polling slice,
ten returned results and a ten-second observation horizon. Method order
alternates. Dataset loading and initial memory setup are excluded; input
preparation, prefix work, semantic work, result retrieval and witness inspection
are included. The feedback method allocates a 5 ms work slice after each word
before continuing the next observation. Those slices may overrun at an atomic
calculation. The reported latency is actual elapsed time, not the slice setting.

| Memory and lexical order | Paired trials | Production: first useful leader | Feedback: first useful leader |
| --- | ---: | --- | --- |
| Lightweight, original order | 3 | Not reached within 10 s, all trials | Median 840 ms; range 753–895 ms |
| Brightness, original order | 3 | Median 969 ms; range 912–1,014 ms | Median 806 ms; range 785–823 ms |
| Lightweight, reversed order | 1 | Not reached within 10 s | 847 ms |
| Brightness, reversed order | 1 | 963 ms | 818 ms |

The brightness median is approximately 17% shorter. The lightweight baseline is
censored at ten seconds, so an exact speedup cannot be calculated. The reversed
controls establish success in those runs, not a timing distribution.

The feedback method needs one or two completed interpretations before the
intended answer leads; the brightness baseline needs 218–219. The witnesses
confirm a cup target and all eight intended modifiers. Every successful run
keeps kitchen leading through the ten-second horizon. The trials do not wait
for all alternative interpretations to finish.

Raw timelines, witnesses and the aggregate measurements are recorded in
[experiments/feedback](experiments/feedback/). The much faster primary result
in the earlier continuation-only experiment depended on favorable lexical
ordering and failed its brightness and reversed-order controls. The current
trial spends more time evaluating prefixes and reaches the supported meaning
in all four tested conditions.

## Scope and remaining limits

- Work extending previously evaluated interpretations receives priority. Within
  a connection, the meanings of formed operands order the next combinations.
  Unfinished operand meanings remain packed until their result is available.
  The trial uses no fixed confidence threshold, irreversible single-hypothesis
  commitment, word-specific rule or extra continuation reward.
- Each preview selects facts from one memory world. Identical computation can
  be reused, but different worlds and joint concept selections remain separate.
  The maximum preview weight orders work; it is not a sum of world weights.
  Prefix inspection does not publish changes to memory.
- The core computes definitive factors again when a completed interpretation is
  emitted. Small complete searches preserve meanings, alternatives and raw
  factors. The original parser remains a deferred source of further forms.
  This proves small-case preservation, not a globally optimal search order.
- A local expansion can still overrun its slice. Searching for the strongest
  eligible existing operand can also invoke the original chart when no maximum
  fit has yet been established. Fine-grained interruption and broader scheduling
  are remaining implementation work; this trial does not demonstrate a hard
  response-time bound or performance on arbitrary long inputs.

The inspected production baseline was local revision `3cbce5c`, with the same
tree as PR #125 revision `9fac6ef08d271eae2ea52d0b769904641f799a45`. Changes are
confined to evaluation tools, research tests and documentation in that trial.
The later production integration is not included in these historical numbers.

## Reproduction

The commands below now exercise the shared runtime. Reproduce the historical
prototype on its recorded revision rather than treating new runs as the old trial.

```sh
PYTHONHASHSEED=0 uv run python -m evals.trace_feedback docs/experiments/feedback/cases.json --seconds .2
uv run python -m evals.bench_continuation --facts docs/experiments/continuation/weight-facts.json --methods baseline feedback --expected-modifier light_weight_property --trials 3
uv run python -m evals.bench_continuation --facts docs/experiments/continuation/brightness-facts.json --methods baseline feedback --expected-modifier light_brightness_property --trials 3
```

For the two lexical-order controls, add `--reverse-meanings --trials 1` to the
corresponding benchmark command. For the tighter prefix check, use
`--seconds .05`. JSON traces contain every observed prefix, top representative
meanings, factors and individual assertion results.

Focused validation passes 38 tests: prefix behavior, independent worlds,
unchanged stored facts, replacement rather than repeated multiplication of
selection factors, and complete small-case equivalence of meanings and raw
weights. Ruff passes. A full-suite fail-fast run stops at the existing normal
engine failure where `red cup`, after `cup is blue`, returns a new whole-phrase
concept before the expected modified cup. That test does not use the prototype,
and production files are unchanged. No full-suite pass is claimed.
