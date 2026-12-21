# Scoring

Scores compare interpretations that can execute. A high score cannot
repair a missing required operand or authorize an incompatible update.

## Semantic comparisons

Each direct label contributes one sparse coordinate of strength 1.
Imported weighted vectors retain their strengths. Projection follows
positive parent links and averages contributions by link weight. A single
link preserves its input. Fixed-depth projection retains terminal axes.
Arithmetic addition and subtraction clamp each coordinate to [0, 1].

Inference compares a request (left) to a candidate (right). When one
label explicitly names an ancestor of the other, compare at that ancestor.
A whole concept contributes its own labels and inherited coordinates.
Count each coordinate at its first resolution, even when multiple paths
reach it. The same coordinate may occur at different depths on each side.

Each requested feature sets its own reference specificity `r` after
axis selection and ancestor alignment. For a coordinate of specificity
`s`, use `r * min(1, s / r)^2 * overlap`. Overlap is the smaller
of the two activations, capped at the requested feature's activation.
A zero reference contributes zero. The cap keeps manually assigned
ancestor weights from exceeding the request. Only the relative
specificity is squared. A full match retains its original weight.

For example, matching an axis of specificity 0.3 directly contributes
0.3 at full activation. Reaching that same axis through a request of
specificity 0.6 contributes 0.15.

Select the maximum weighted overlap on each inheritance path. A tie
selects the finer axis. Paths that converge on the same winning axis
count it once. Average the distinct winners for each requested feature.
If multiple requested features select the same axis, count its largest
share once. Candidate-only features cannot add weight to the denominator.

Normalize the resulting overlap by the sum of requested feature
weights times their activations. The specificity reported for
scoring is that available weight divided by total requested activation.
Multiplying agreement by specificity thus applies the winning weights
once. An all-zero specificity request has zero contribution.

- Whole concepts include requested attributes in the denominator. A
  missing value reduces coverage. A conflicting value reduces observed
  agreement. Both give zero overlap on that attribute. A more general
  value can match within the branch, but membership in the attribute
  dimension alone gives no agreement between different values.
- Explicit slot weights select attribute values or the corresponding
  branch of inherited features. A forwarding slot without operations or
  weights supplies no additional evidence.
- An unweighted source with vocabulary properties selects those axes.
  Operation context compares attribute values or direct branch features.
- An explicit origin comparison adds one log unit for agreement or
  subtracts one for disagreement, scaled by confidence. Unknown origins
  contribute zero.

The standalone symmetric vector affinity remains available for numerical
experiments. It does not calculate directional connection scores.

## Relative weights

By default a spelling divides mass among meanings and then among variants
of each meaning. Imported entries can supply explicit priors.

A reading starts with the sum of the log priors of its lexical senses.
A shared token contributes once. Implicit nodes have no lexical prior.
An observation contributes `confidence * affinity * specificity * importance` for each distinct
comparison in the reading. The default confidence is 1. Values in [0, 1]
scale the observation separately from the specificity already used by
the semantic comparison. Zero affinity adds zero to the log weight.
These relative weights are uncalibrated.

Each unqualified subject binding starts with an equal share of the reading's mass.
Pending alternatives carry their own binding, lexical prior, comparison
contributions and observation provenance. Neutral bindings can be shared.
A joint path contains each turn's own log weight. There is no
cumulative score on a concept address.

When answering, observations already present in the projected path
are excluded from further scoring. Other active observations can support
the same reference. For one subject, let b be a
binding's log prior and g its comparison score. The contribution is
`logsumexp(b + g) - logsumexp(b)` over alternative readings, so the
prior is not learned again. This conditional view is distinct from the
joint path in which the two references can differ. It does not assign
prior odds to a new individual versus a previously mentioned one.
Superseded groups cease to contribute.

Independent groups combine by adding log weights. When mutually
exclusive paths have the same result, log-sum-exp adds their mass.
Chart compaction, projection and overwriting use this same rule.
Pending branches store normalized log weights and separate evidence.
After a statement is accepted, repeating its explicit ID skips the update.
Omitting the ID treats each statement as a fresh observation.

```python
from slang_language import Engine, load_knowledge

engine = Engine(load_knowledge("datasets/spatial-world"))
engine.interact("mouse belongs in office", observation_id="observation-1")
result = engine.interact("computer-mouse home?")
for candidate in result.execution.candidates:
    print(candidate.value, candidate.weight)
```

An answer candidate represents the whole set of simultaneous values.
A path with no supported answer contributes its mass to `None`.
Within a path, query readings share its mass in proportion to their
weights, splitting among matching subjects. The same answer in separate
paths accumulates their mass. The rendered response
still requires agreement. No confidence cutoff is implied.
The CLI exposes candidate and pending weights with `--trace`.
