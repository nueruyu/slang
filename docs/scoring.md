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

Pool the paths of implicit IDs and scoped attribute values together.
Each path has the activation of its requested feature as its weight.
Never average a subject to one vote before adding its attributes.
For example, two subject paths and one missing value path with unit
activations give coverage 2/3.

1. Use the selected axis as the reference, or the top of each path for
   a whole-concept request. For a scoped value the reference may lie
   above its axis, but only coordinates inside the scope supply evidence.
2. At each level take the smaller activation, capped by the requested
   feature's activation. Split the overlap across incoming request paths.
3. Compute the extent of the matched level by multiplying scales between
   that level and the reference. Scales below the match play no role.
   The provisional specificity is one minus that extent. The reference
   itself has zero specificity. An unknown extent supplies no specificity.
4. Keep the level with the greatest product of overlap and specificity
   per path, breaking ties by overlap. Keep both factors from that level.
5. Divide the sum of winning products by the total requested path weight.
   Missing paths remain in the denominator. Report affinity separately
   as agreement times coverage. The aggregate specificity is weighted
   by matched mass, so affinity times specificity reproduces the pooled
   contribution without cross terms between paths.

This provisional transformation saturates for small extents. An association
that branches into two distinct references supplies two paths. In the
bundled world, cup and kitchen share a household association through both
world and communication. High contribution alone cannot establish identity.

WordNet imports declare hypernyms without estimating ranges from vocabulary
size. Regenerate fragments containing the removed concept field
`specificity`.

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
An observation contributes `confidence * affinity * specificity * importance` for each distinct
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
