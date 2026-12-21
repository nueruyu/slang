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

At each requested level, compute `sum(w * min(x, y)) / sum(w * x)`
over the request's axes. Extra candidate axes carry no penalty.
Average these level scores using each requested level's specificity
as its weight. This is the activation-weighted mean specificity of its
nonredundant axes. A wider level does not get a larger vote merely by
having more axes. If all requested weights
are zero, use unweighted agreement with zero specificity. Shared
specificity averages the weights of shared axes by combined activation,
excluding ancestors already represented by shared descendants.

- Whole concepts also compare attribute values when both specify them.
  Pool labels and comparable attributes by summed level specificity. An unspecified
  color provides no evidence. Different known colors disagree on color.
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
