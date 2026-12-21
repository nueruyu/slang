# Scoring

Scores compare interpretations that can execute. A high score cannot
repair a missing required operand or authorize an incompatible update.

## Semantic comparisons

Each direct label contributes one sparse coordinate of strength 1.
Imported weighted vectors retain their strengths. Projection follows
positive parent links and averages contributions by link weight. A single
link preserves its input. Fixed-depth projection retains terminal axes.
Arithmetic addition and subtraction clamp each coordinate to [0, 1].

Inference uses `match_terms` for whole concepts, slots and operation
contexts. The left operand is the request. The right operand supplies
evidence without changing the request. For example, an entity request
fully matches a cup. A cup request only partly matches an entity.

A whole concept includes its labels and requested attributes. An explicit
axis selects the corresponding attribute values or inherited branch.
Within a branch, project each direct coordinate independently and keep
the strongest activation per axis. A weak additional match cannot dilute
existing evidence. Remove redundant shortcuts before counting paths.

For each requested feature of specificity `r`, use the following rule.

1. Count the request paths from its most specific features to each
   coordinate. This is independent of the candidate.
2. For a coordinate with specificity `s` reached by `n` paths, compute
   `r * min(1, s / r)^2 * overlap / n`. Overlap is the smaller activation,
   capped at the activation of the requested feature. The division
   allocates shared evidence across incoming paths exactly once.
3. Take the maximum along each path, then average over all requested
   paths of the feature, including paths with zero overlap.

For example, suppose a request has three paths. Two converge on D and
one reaches E. If only D and E match, their weighted overlaps contribute
`(D / 2 + D / 2 + E) / 3`. The denominator stays three if a more specific
match later wins on one path. Matching the request itself satisfies all
three paths.

Normalize the sum by the requested specificity weights times their
activations. The specificity passed to scoring is this same capacity
divided by total requested activation. A full match retains the requested
specificity. Zero specificity contributes zero.

- Missing requested attributes lower coverage. Conflicting values lower
  agreement. Both supply zero overlap. More general attribute values
  can match, but a shared dimension alone does not imply matching values.
- An unweighted slot that simply forwards an operand supplies no
  additional evidence.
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
