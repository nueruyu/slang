# Incremental understanding

Ordinary, incremental and budgeted text execution use the same feedback loop.
Relation and semantic evaluation are separate responsibilities that advance as
input arrives. The [possibility contract](possibility-evaluation.md) defines
weights; this page explains their incremental use. The [architecture](architecture.md)
defines the shared lifecycle and [development](development.md) lists APIs.

## Observing a prefix

For `red cup is light`, retain alternatives as each concept arrives:

1. `red` supplies possible meanings and pending connections.
2. `cup` permits a modified cup, while other interpretations remain available.
3. `is` permits operations on that formed concept.
4. `light` supplies operand alternatives. Their requirements determine relation
   fitness; semantic operations and comparisons with memory determine the
   resulting meanings.

A following `cup is big` can concern the same cup or another cup. Each complete
combination has its own memory. Punctuation guides the language adapter but is
not a rule that erases earlier possibilities.

An unfinished relation retains pending operands. Semantic evaluation computes
only operations whose operands are available; an inner result becomes the next
outer operand. A pending result supplies neither an invented value nor an
evaluated factor. Possibility search may revisit alternatives before the next word.
Result retrieval never publishes one favored interpretation into other worlds.

The [word-by-word examples](incremental-ranking-examples.md) are provisional
ranking targets, not guarantees about current search quality. The
[production measurements](production-feedback.md) describe measured limits.

## Prefix weight

Let $n$ be the number of words observed within the current input, and $h$ one
interpretation of that prefix in one worldline. $W_{\mathrm{prev}}(h)$ is the selected worldline's
weight before this input, not its weight at the preceding word.

Using the existing [weight equations](scoring.md#world-weights), define

$$
R_n(h)=\prod_{r\in\mathcal R_n(h)}a_{r,n}(h),\qquad
Q_n(h)=\prod_{s\in\mathcal S_n(h)}q_{s,n}(h),\qquad
C_n(h)=\sum_{k\in\mathcal K_n(h)}d_{k,n}(h),
$$
$$
F_n(h)=L_n(h)R_n(h)Q_n(h)\exp\bigl(cC_n(h)\bigr),
\qquad
W_n(h)=W_{\mathrm{prev}}(h)F_n(h).
$$

| Quantity | Meaning |
| --- | --- |
| $L_n$ | Supplied lexical factors for the selected interpretation of observed words |
| $\mathcal R_n$, $a_{r,n}$ | Distinct recognition factors obtained from concept interpretations and their relational context |
| $\mathcal S_n$, $q_{s,n}$ | Distinct evaluated concept selections and their existing/new factors |
| $\mathcal K_n$, $d_{k,n}$ | Distinct evaluated explicit comparisons or input-premise comparisons with the selected world's preceding facts |
| $c$ | Confidence of the current input; observing another word does not introduce another independent confidence factor |

The factors are those already defined for concept recognition, remembered
concept selection and explicit comparisons. Operand requirements provide
fitness evidence; they do not choose existing/new alternatives. There is no added reward for proceeding
with a favored interpretation. An ordinary assertion does not automatically become
a premise about preceding memory. For example, a movement source supplies a
premise; its destination supplies the update.

The sets contain only evaluations already available. Pending factors retain
their pending status; their absence from a partial product is not a claim that
their value is one. The product is a provisional weight while factors remain
unevaluated. In particular, a new-concept factor depending on the best eligible
existing match stays pending until that comparison scope is resolved.

Early comparison of a formed description with memory supplies a tentative
concept-selection factor. When its description is refined or its role becomes
clearer, update that same selection. Do not add an independent similarity bonus
and later count the selection again.

## Updating instead of counting again

For a positive-weight interpretation continuing the same preceding worldline,
let $F_{\mathrm{old}}$ and $F_{\mathrm{new}}$ be its factors before and after a
new evaluation. Then

$$
\log W_{\mathrm{new}}
=\log W_{\mathrm{old}}
-\log F_{\mathrm{old}}
+\log F_{\mathrm{new}}.
$$

This also applies when another inner result is computed without a new word.
Unchanged factors cancel. A newly available factor enters once; a revised
comparison replaces its earlier value. The equation defines the result, not a
requirement to recompute every unchanged term. A different preceding worldline
uses its own preceding weight and facts.

For example, with the existing concept-selection uncertainty 0.05, a
contribution changing from 0.4 to 0.8 changes its selection factor from 0.41 to
0.77. The updated weight includes 0.77 once, not the product of 0.41 and 0.77.

## Selecting the leading interpretation

Among interpretations evaluated sufficiently to compare the same observed prefix,

$$
h_n^*=\operatorname*{arg\,max}_{h\in\mathcal H_n^{\mathrm{eval}}}W_n(h).
$$

Possibility search gives work extending a well-supported leader priority while
retaining other interpretations. A loss of applicability, an improved competitor
or an unresolved competition can direct work back to an alternative.

Unevaluated alternatives do not have zero weight. A leading evaluated
interpretation is not certified globally best, and its relative weight is not
calibrated confidence. Work allocation remains an execution policy rather than
an additional factor or a reason to discard worlds.

## Verification cases

| Case | Required property |
| --- | --- |
| An unknown concept moves to a known location | Retain an attribute-inference alternative and its later reuse |
| A new description gains multiple attributes | Retain partial parent explanations and the no-parent alternative |
| Repeated modifiers followed by a question | Fitting relations must not lose weight simply because there are many of them |
| Independent binary numeric outcomes | Return an evaluated answer before enumerating their full Cartesian product |
| A statement followed by a question | Let each evaluated statement world proceed without waiting for its siblings |
| Different worlds return the same value | Preserve each world's weight and memory independently |

Use hand-calculated factors for small cases. Compare direct and optimized paths
against those values, not just against each other. Answer expectations should
state the memory and intended interpretation explicitly.

## Measuring useful latency

Use the same vocabulary, initial facts, input and expected answer for both
revisions. Include input preparation, relation search, semantic work and answer
retrieval in elapsed time. Report the first plausible leading answer, whether
it remains a leader, and any unresolved ties. An expected answer is a measurement
target only; it must not guide the search.

For the repeated-modifier probe, the memory contains a lightweight cup in the
kitchen. The question is eight occurrences of `light`, followed by `cup where?`.
Inspect the all-lightweight interpretation separately from brightness and
whole-phrase-new interpretations. Distinguish a low evaluated weight from an
interpretation that search has not reached.

Old timing and ranking measurements from different weighting formulas are not
current behavior. Record revision, parameters and commands with each new
measurement; see [evaluation](evaluation.md).
