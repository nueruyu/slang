# How to test a model change

The [conceptual model](conceptual-model.md) sets constraints on a solution.
The [research hypotheses](research-direction.md#research-hypotheses) make
claims to test. The [current calculation](scoring.md) is one implementation.
A passing suite establishes only the properties it observes.

## Before editing

1. Identify the rule and what should stay invariant. State an input pair
   that should behave differently and one that should stay equivalent.
   Specify what result would count against the hypothesis.
2. Record the base revision, dataset, split, command and relevant configuration.
   For a stacked PR use its parent for attribution and the stack base for
   cumulative changes. Save the [baseline](evaluation.md#comparing-revisions).
3. Change one factor at a time. If data and code must change together,
   isolate their effects where possible and report any confounding changes.

## Verify the implementation first

```mermaid
flowchart TD
    A["Prediction and baseline"] --> B["Smallest contrasting examples"]
    B --> C["Implement the general rule"]
    C --> D{"Matches the design?"}
    D -->|No| C
    D -->|Yes| E["Compare cases and internal values"]
    E --> F{"Prediction supported?"}
    F -->|No| G["Record counterexample and cause"]
    G -->|New hypothesis| A
    F -->|Yes| H["Record evidence and limits"]
```

Trace the rule from input through all consumers. Check that the reference
implementation, optimized paths and public entry points agree. For an
intentional partial experiment, identify which paths still use the old
rule. Preserve the baseline outside the production path.

For semantic comparisons, inspect the following where applicable.

- Reverse the operands. Check affinity, specificity
  and final contribution separately.
- Compare a named concept with an equivalent composition. Repeat a parent
  or subdivide a link while preserving its total scale and activation.
- Contrast a missing value, a competing value and an unrelated field.
  Test unknown calibration separately from a known unit scale.
- Increase shared ancestry without changing the information deficit; affinity
  must stay constant. Independent deficits must produce multiplying affinity
  factors. Keep specificity and reference weighting fixed when isolating affinity.
- Verify that alternatives survive and that facts stay on compatible branches.
- Carry fractional, negative, zero and above-one values through formation,
  storage, another operation and comparison. Compare equivalent static,
  formed and remembered representations, including optimized execution.

For example, request a red cup and compare a plain cup, a blue cup and
a lightweight cup. Blue supplies no red component. Compare it also with an explicit
exclusion of red, which reverses that component.
The plain and lightweight cups should have equal affinity, while the
extra weight detail should leave specificity unchanged. Test both quantities
independently. See the [worked example](scoring.md#information-weighted-overlap).

## Diagnose a failure

Use the baseline to establish when the issue appeared. Use the smallest
reproduction to establish why. A failure can have both a time of introduction
and a design cause.

| Finding | Response |
| --- | --- |
| Existing defect | Reproduce on the base and separate it from the change. |
| Regression | Identify the changed path and add a regression test. |
| Design mismatch | Restore the agreed rule before assessing the hypothesis. |
| Counterexample to a hypothesis | Preserve it and explain which prediction failed. |
| Insufficient grammar, data or context | Identify the missing evidence and test it separately. |
| Several defensible interpretations | Check retention and isolation. Use a probe for ranking without a unique target. |

Keep uncertain causes explicit. Do not tune a score to recover an expected
answer or move a failing case to another split because it failed.

## Report the result

In the PR, record the prediction, baseline, change, observed differences,
counterexamples and limits. Link reproducible commands and CI artifacts. Keep generated reports outside
version control; retain handwritten inputs and concise findings. Distinguish
new failures from unchanged limitations. State what the evidence supports,
what remains untested and which experiment would distinguish competing
explanations. Update the relevant model or scoring document if the rule changes.
