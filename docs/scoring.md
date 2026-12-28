# Scoring

Scores compare interpretations that can execute. A high score cannot
repair a missing required operand or authorize an incompatible update.

## Semantic comparisons

Each concept supplies its implicit ID attribute at unit strength.
Labels specify which concepts supply inherited attributes.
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

Each requested feature starts at its own resolution with scale 1.

1. Count paths from the most specific requested features to each coordinate.
   The candidate cannot change these counts.
2. Divide overlap by the number of incoming request paths. Overlap is the
   smaller activation, capped at the activation of the requested feature.
3. Multiply this share by the product of child-to-parent scales along the
   path from the request to that coordinate. Take the maximum along each
   path, then average over all its paths, including zero matches.

An uncalibrated edge supplies no partial credit across the gap. The
request still retains its full denominator and closer matches. WordNet
imports declare hypernyms without estimating ranges from vocabulary size.
Regenerate fragments containing the removed `specificity` field.

For example, suppose a request has three paths. Two converge on D and
one reaches E. If only D and E match, their weighted overlaps contribute
`(D / 2 + D / 2 + E) / 3`. The denominator stays three if a more specific
match later wins on one path. Matching the request itself satisfies all
three paths.

Normalize by the sum of requested activations. Pool attributes and
subject evidence using their requested activation mass. The relative scale
has already been applied to each inherited match. For example a request
for cup fully matches red cup, while the reverse request has half coverage
when cup and red have equal activation and no color is known.

- Missing requested attributes lower coverage. Conflicting values lower
  agreement. Both supply zero overlap. More general attribute values
  can match, but a shared dimension alone does not imply matching values.
- An unweighted slot that simply forwards an operand supplies no
  additional evidence.
- An explicit origin comparison adds one log unit for agreement or
  subtracts one for disagreement, scaled by confidence. Unknown origins
  contribute zero.

## Relative weights

By default a spelling divides mass among meanings and then among variants
of each meaning. Imported entries can supply explicit priors.

A reading starts with the sum of the log priors of its lexical senses.
A shared token contributes once. Implicit nodes have no lexical prior.
An observation contributes `confidence * affinity * importance` for each distinct
comparison in the reading. The default confidence is 1. Values in [0, 1]
scale the observation once. Zero affinity adds zero to the log weight.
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
