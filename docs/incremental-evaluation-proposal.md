# Incremental evaluation proposal

Text execution feeds intermediate semantic results back into work selection.
It keeps the existing meaning model and weight equations. Relation evaluation
and semantic evaluation remain separate responsibilities, but both can advance
while input is arriving. Ordinary, incremental and budgeted language execution
share this flow. The [earlier experiment](feedback-search-experiment.md) records
prototype measurements; [production validation](production-feedback.md) records
the integration and its limits.
The [word-by-word examples](incremental-ranking-examples.md) define provisional
behavioral targets independently of the search implementation.

## Flow

```mermaid
flowchart TD
    A["Input"] --> B["Observation"]
    B --> C["Hypothesis update"]
    C --> D["Work selection"]
    D --> E["Relation evaluation"]
    E --> F["Semantic evaluation"]
    F --> G["Weight update"]
    G --> H{"Continue search?"}
    H -->|Needed and within budget| D
    H -->|Wait or budget exhausted| I["Result retrieval"]
    I -->|Next input| B
```

A hypothesis is one interpretation of the observed prefix in one worldline,
not a new kind of concept. It can contain pending operands. An unfinished
relation retains those operands; it does not fail because a future input has
not arrived. Semantic evaluation computes only operations whose operands are
available. An inner result can be used by the next outer relation immediately.
Several pending operations can form one continuation when their declared result
shapes fit the next operand. The missing result is still pending: it supplies
neither an invented target meaning nor an evaluated operand factor. Once the
operand arrives, the ordinary binding rules validate the completed formation.
Work selection can revisit a different interpretation before another word
arrives. It does not require the whole supplied input to form one completed
interpretation first.

Result retrieval can expose provisional meanings and answers. It does not
publish one chosen hypothesis as a fact shared by alternative worlds. Each
hypothesis retains its own memory and selections.

## Prefix weight

Let $n$ be the number of words observed within the current input, and $h$ one
hypothesis about that prefix. $W_{\mathrm{prev}}(h)$ is the selected worldline's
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
with a favored hypothesis. An ordinary assertion does not automatically become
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

For a positive-weight hypothesis continuing the same preceding worldline,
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

## Selecting the leading hypothesis

Among hypotheses evaluated sufficiently to compare the same observed prefix,

$$
h_n^*=\operatorname*{arg\,max}_{h\in\mathcal H_n^{\mathrm{eval}}}W_n(h).
$$

Give work extending a well-supported leader priority, while retaining other
interpretations. A loss of applicability, an improved competitor or an
unresolved competition can direct work back to an alternative.

A candidate criterion for how strongly to concentrate work is the margin
between the two strongest comparable evaluated hypotheses:

$$
g_n=\log W_n(h_n^{(1)})-\log W_n(h_n^{(2)}).
$$

A larger margin favors extending the leader; a small margin calls for exploring
competing hypotheses. A threshold $\tau$ can implement this work-allocation
policy. Its value is not selected or agreed here; use the contrasting examples
to test it. It must not alter the weight equations or remove retained worlds.

An unevaluated hypothesis is not a zero-weight competitor. With fewer than two
comparable evaluated hypotheses, the margin is unavailable, not infinite.
Even when available, the margin only describes the evaluated competition;
it neither proves global superiority nor supplies calibrated confidence.
Work selection still needs to expose competitors under the available budget.
The policy for allocating that exploration remains part of the experiment.

## What changes

The current input's weight formula is unchanged. What changes is when factors
become available, when existing factors are replaced, and how their current
values influence subsequent work. The leading hypothesis is provisional.
Low-ranked alternatives survive, and a later operand can change which earlier
meaning receives priority.
