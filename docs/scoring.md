# Scoring

Scores compare interpretations that can execute. A high score cannot
repair a missing required operand or authorize an incompatible update.

## Semantic comparisons

The [conceptual model](conceptual-model.md#what-a-concept-inherits)
defines attributes and inheritance. [Projection and arithmetic](architecture.md#computing-meaning)
serve different purposes from the comparison described here.

Inference uses `match_terms` for whole concepts, slots and operation
contexts. The left operand is the request. The right operand supplies
evidence without changing the request. For example, an entity request
fully matches a cup. A cup request only partly matches an entity.

### Information-weighted overlap

The matcher compares the information carried by scoped attributes
and inherited IDs. With an explicit axis, restrict both operands to that
axis. Otherwise include every subject and value scope. An attribute value
outside its axis hierarchy retains its own ancestry within the binding.

The current formula assumes additive information across distinct refinements.
Correlated properties may overstate the evidence. The numerical examples
below test the calculation under the bundled ranges. They do not establish
that these ranges predict human judgments.

For a declared range fraction `r`, use `-log2(r)` bits. The ranges in the
bundled worlds are provisional. These units describe the model's relative
ranges and do not estimate empirical word frequencies.

- Record each direct refinement once per scope, omitting shortcuts implied
  by another parent. Multiply activation along each path independently of
  range. Keep the strongest activation when paths meet at the same link.
- If a value describes itself on an axis, count a duplicated refinement
  under that axis. This lets a standalone value match its occurrence on a
  different subject. Repeated ancestors within one field add no evidence.
- Derived ranges already occur in the underlying constraints. Where an
  explicit scale and a derivable scale both apply, retain only the positive
  excess of declared bits over explained bits. For instance, a color
  occupying a tenth of its axis adds 3.322 bits, even if the compound also
  declares a tenth of its parent's range.
- Scale each refinement by its activation. Use componentwise minima for
  shared information and maxima for the union. IDs that carry no independent
  information do not distinguish two otherwise equivalent descriptions.

### Signed affinity

For each requested field, let `A` be its requested mass, `B` its observed
mass and `C` the sum of shared minima. Compute the competing mass
`X = min(A - C, max(0, B - C))` within that field. It contributes `C - X`.
A missing value has no competing mass. An explicit exclusion opposes the
corresponding value while preserving the subject and other attributes.
Each inherited ID is an independent coordinate, so distinct subject IDs
cannot cancel shared ancestry.

Let `T` be total requested mass and `K` the requested mass in observed
scopes. With `S = sum(C - X)`, agreement is `S/K` when K is positive and
unknown otherwise. Coverage is `K/T`. Their product gives directional
affinity `S/T` in [-1, 1]. For two equal four-bit values, sharing three,
two or one bits yields affinity 0.5, 0 or -0.5 respectively.

Specificity remains `D/U`. D counts the requested bits and the union with
competing values on requested fields. U also includes finer refinements
below a satisfied value and unrelated fields. The contribution is affinity
times specificity. A negative contribution lowers the log weight.

When a value on a requested field lacks calibration, use structural
coordinates for the entire affinity calculation. Compare independent
constraints by activation, including alternative values on the same field.
Inherited coordinates can satisfy a request without adding redundant
conditions. This avoids pooling a count of values with a count of scopes.
Only measured bits set specificity. With no calibrated request bits the
contribution is zero. A declared scale of 1 carries zero bits and is known.
A missing request scope yields no comparison.

| Request | Candidate | Affinity | Specificity | Contribution |
| --- | --- | ---: | ---: | ---: |
| cup | red cup | 1.000 | 0.912 | 0.912 |
| red cup | cup | 0.912 | 1.000 | 0.912 |
| red cup | blue cup | 0.823 | 1.000 | 0.823 |
| red cup | not red cup | 0.823 | 1.000 | 0.823 |
| red cup | light cup (weight) | 0.912 | 0.919 | 0.837 |
| cup | kitchen | 0.398 | 0.656 | 0.261 |

These are measurements on spatial-world with no slot weight. Cup carries
34.219 bits across its inherited links. Red, blue and light each add
3.322 bits. Blue offsets the requested red by 3.322 bits. Light
enters only U because the request leaves weight unspecified.

### Selecting an axis

A selected concept retains the information it inherits. Only refinements
along the selected branch enter the comparison. In spatial-world, selecting
`spatial` keeps its link to `world` (2.322 bits). The `at` and `cup` branches
add 5.322 and 7.644 distinct bits, respectively. Their shared 2.322 bits
give an affinity of 0.304 and a contribution of 0.152. Selecting `cup`
itself likewise preserves all 34.219 bits of its ancestry.

For a bound property, the axis qualifies the value. Sharing the field name
alone supplies no evidence that two values agree. Red and blue therefore
share zero bits and yield affinity -1 on color alone.

## Where comparisons apply

Missing requested fields lower coverage. Competing values lower agreement.
Values can still share an intermediate refinement. A slot that simply
forwards an operand contributes no extra evidence unless explicitly weighted.

The current origin check compares an expected value with the members of
the stored location before the update. An exact match adds one log unit,
a mismatch subtracts one and missing evidence contributes zero. Confidence
scales that adjustment. This separate memory check does not use `match_terms`.
The [reference question](research-direction.md#open-design-questions)
remains open.

## Relative weights

By default a spelling divides mass among meanings and then among variants
of each meaning. Imported entries can supply explicit priors.

A reading starts with the sum of the log priors of its lexical senses.
A shared token contributes once. Implicit nodes have no lexical prior.
An observation contributes `confidence * affinity * specificity * importance` for each distinct
comparison in the reading. The default confidence is 1. Values in [0, 1]
scale the observation once. Zero affinity adds zero to the log weight.
These relative weights are uncalibrated.

### Choosing a subject for a write

Freeze the retrievable subjects before the turn. Within each history,
compare the incoming description with the subject as it stands before
the write. Use the directional contribution above with inherited attributes
and the current values in that history. A cleared attribute masks earlier
values. Only explicit exclusions count as negative evidence. Values without
vocabulary definitions remain in memory but are not recursively expanded
into comparison axes. A vocabulary entry alone is
not evidence of an earlier observation. An explicit heap address already
selects its subject.

Given contributions `s_i` and uncertainty `e` (default 0.05), allocate

- `existing = e + (1 - 2e) * max(0, max_i s_i)`
- `fresh = 1 - existing`
- `weight_i = existing * exp(s_i) / sum_j exp(s_j)`

Without existing candidates, fresh receives all the mass. Duplicating an
existing candidate cannot change the split. Zero and negative contributions
have the same effect on the split, but compete differently within the
existing group. For example, an exact match leaves 5% for a new subject
whether one or ten such subjects exist. These are provisional priors,
not measured frequencies. Configure them with `ReferencePrior(uncertainty=...)`
when creating memory. Source confidence and subsequent evidence are separate.

Select once for all effects on the same term. Apply the description's
modifiers to the selected subject before the predicate, whether the
subject is fresh or reused. A fresh subject inherits static definitions
and starts without edits from other subjects. Condition the joint choices
on compatible writes before applying evidence. Reading a question never
introduces a new subject.

### Tracking evidence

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
joint path in which the two references can differ. It does not apply
the reference prior again.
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
paths accumulates their mass. For one requested attribute and one read
per interpretation, return the unique highest-weight outcome. A plurality
is sufficient. A leading `None` or a tie (using the same `math.isclose`
comparison as the ranking report) yields no answer. Multi-attribute requests
retain their distributions without selecting a single answer. Selection
does not update memory or discard the other candidates.
The CLI exposes candidate and pending weights with `--trace`.
