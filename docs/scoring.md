# Scoring

See [agreed terminology](terminology.md) and the [planned possibility-evaluation
boundary](possibility-evaluation.md). The latter is not yet implemented; current
execution behavior described here must not be mistaken for that target.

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
axis. Otherwise use the subject and the requested value scopes. An attribute
value outside its axis hierarchy retains its own ancestry within the binding.

The current formula adds information across distinct attributes.
Correlated properties may overstate the evidence. The numerical examples
below test the calculation under the bundled ranges. They do not establish
that these ranges predict human judgments.

For a declared range fraction $r$, use $I(r)=-\log_2(r)$ bits.
For a path $p$, its relative range is $R(p)=\prod_{e\in p}r_e$,
and $I(R(p))=\sum_{e\in p}I(r_e)$. The ranges in the
bundled worlds are provisional. These units describe the model's relative
ranges and do not estimate empirical word frequencies.

- For each allowed route multiply relative scales along the route.
  With unit activations, the smallest product gives the most information.
  Compute this without enumerating routes. Starting at the roots with zero,
  use the maximum of `activation * (additional bits + parent bits)` over
  direct parents. Omit shortcuts implied by another parent.
- Keep each ancestor available for matching. The total for one subject
  is its strongest path. Shared information is the maximum of the minima
  at common coordinates. A request for an ancestor on a shorter path
  can still match fully. An explicit axis restricts paths before pooling.
- Bound values stop at the field. When several distinct values are
  explicitly specified on one field, each supplies its strongest path.
  Charge common increments once, keeping the strongest activation.
- If a value describes itself on an axis, count a duplicated refinement
  under that axis. This lets a standalone value match its occurrence on a
  different subject. Repeated ancestors within one field add no evidence.
- Derived ranges already occur in the underlying constraints. Where an
  explicit scale and a derivable scale both apply, retain only the positive
  excess of declared bits over explained bits. For instance, a color
  occupying a tenth of its axis adds 3.322 bits, even if the compound also
  declares a tenth of its parent's range.

### Affinity from information deficit

For each already projected information coordinate, let $q_i$ and $b_i$
be the signed information carried by the request and candidate. The sign
is its direction; the magnitude includes its numeric activation and relative
scale. Overlap and requested mass are

$$
h(q_i,b_i)=\operatorname{sgn}(q_i b_i)\min(|q_i|,|b_i|),
\qquad m(q_i)=|q_i|.
$$

Thus equal negative values agree, opposite signs oppose, and a missing
coordinate contributes zero overlap. For one information bit, 0.5 against
1 supplies 0.5 overlap, and 0.5 against -1 supplies -0.5. No sign-dependent
comparison formula or positive-only conversion is used.

Within an attribute, sum the prefix-deduplicated information increments.
For alternative inheritance paths describing one subject, take the largest
requested magnitude and the overlap of greatest absolute magnitude. These
are two aggregation scopes, not different positive and negative rules.
For comparable scopes $J$, let these aggregates be $H_j$ and $M_j$:

$$
M=\sum_{j\in J}M_j,\qquad H=\sum_{j\in J}H_j,
\qquad \Delta=M-H,\qquad A=2^{-\Delta}.
$$

The deficit is nonnegative because overlap cannot exceed the requested
mass. Affinity is in [0, 1]; signed evidence remains inside $H$, not in the
final affinity. The implementation uses `max(0, M - H)` to protect against
floating-point roundoff. Empty comparable evidence gives $A=1$ through the
same formula. Unknown calibration is resolved as described below.

One unmatched bit halves affinity. One bit with an opposite sign has
overlap -1 and a deficit of two bits, giving affinity 1/4. Matching negative
values give affinity 1. This uses the same signed overlap in every case.
Adding shared information increases $M$ and $H$ equally, leaving the deficit
unchanged. Independent deficits add, so their affinity factors multiply.
There is no separate comparison after selecting a common ancestor.

A declared but unset candidate field is omitted from $M$ and $H$. An absent
field retains its requested mass and supplies zero overlap. Neither is
explicit opposition. Affinity is a relative range factor, not a calibrated
probability of identity or correctness.

An explicit exclusion reverses the value and its inherited components
within the field. It leaves the owner, subject and other fields intact.
Repeated paths count once per direction and opposite components cancel.
Different IDs alone establish neither agreement nor opposition.

### Unknown scales

Resolve calibration within each requested scope before computing overlap. If one
side has no scale, borrow the other side's information weights. Use a matching
coordinate's weight where available; otherwise use the scope's information
(sum of independent field increments, maximum over subject paths). Divide out
numeric activation before borrowing, then apply each side's own signed activation.
Thus a half-strength unknown value compared with an unrelated two-bit value
requests one bit and has affinity 1/2 in either direction at that request strength.

If neither side has calibration, use a common unit comparison weight. This is
not an inferred or stored one-bit fact. A known unit scale remains zero bits and
is never confused with missing calibration. Borrowing creates no coordinates:
a missing attribute or value stays absent. An unset field is still excluded
from value agreement. Only independent constraints request weight; ancestor
coordinates can supply evidence without being counted as new constraints.

The adjustment is local to a comparison. Static definitions, branch-local parent
choices and observed values remain unchanged. Fully calibrated comparisons use
the existing weights without adjustment.

### Specificity and contribution

For each requested scope $j$, let $Q_j$ and $B_j$ be its unsigned
request and candidate information. Attribute values sum independent
increments; subject paths use the strongest path. Let $O_Q$ be the total
information of owning the requested fields and $O_B$ the ownership
information the candidate supplies for those fields. Shared ownership
prefixes count once. An unset field supplies ownership alone; an absent
field supplies neither ownership nor values.

$$
D=\begin{cases}
1 & \text{if either compared side has unknown calibration},\\
\dfrac{O_B+\sum_j\min(Q_j,B_j)}{O_Q+\sum_j Q_j}
& \text{otherwise},
\end{cases}
\qquad C=A D.
$$

Here $A$ is affinity, $D$ specificity and $C$ contribution. The
denominator uses the request's resolution. Candidate detail beyond that
resolution cannot raise $D$. A zero denominator gives $D=0$.
Ownership is included in specificity, not as evidence of matching values.

Unknown calibration does not reduce specificity. A fully calibrated zero-bit
comparison still follows the zero-denominator rule; an absent value is not an
uncalibrated value. Extra candidate fields and detail beyond the requested
resolution have no effect. Never subtract a second penalty for a different value.

For spatial-world a red cup requests 12.288 subject bits, one bit
each for mobility and household context, and 3.644 red bits. Field
ownership adds 6.644 bits for context and 6.966 bits for mobility and
color together, counting the shared attribute prefix once.

| Request | Candidate | Affinity | Specificity | Contribution |
| --- | --- | ---: | ---: | ---: |
| cup | red cup | 1 | 1 | 1 |
| red cup | cup with color unset | 1 | 0.884 | 0.884 |
| red cup | blue cup | 0.080 | 1 | 0.080 |
| red cup | explicitly not red cup | 0.0064 | 1 | 0.0064 |
| orange color modifier | orange fruit | 1 | 0.560 | 0.560 |
| orange color modifier | orange color | 0.080 | 0 | 0 |

### Selecting an axis

A selected concept retains the information it inherits. Only refinements
along the selected branch enter the comparison. In spatial-world, selecting
`spatial` keeps its link to `world` (2.322 bits). The `at` and `cup` branches
add 5.322 and 9.966 distinct bits, respectively. Their shared 2.322 bits
leave a 5.322-bit deficit for an `at` request, giving affinity and
contribution 0.025. Selecting `cup`
itself keeps 12.288 bits and omits the separate mobility and context values.

For a bound property, the axis qualifies the value. Sharing the field name
alone supplies no evidence that two values agree. Red and blue therefore
share zero value bits. With a 3.644-bit request they yield affinity 0.080
on color alone, the same factor as on a cup with otherwise matching fields.

## Where comparisons apply

Connections, reference choices and expectations use `match_terms`.
For an expectation, compare the requested value with each stored member
before writing. Use the strongest contribution for that expectation.
Missing values supply no evidence. Distinct expectations add their
contributions once, scaled by input confidence. A slot that simply forwards
an operand contributes no extra evidence unless explicitly weighted.

## Relative weights

Each lexical entry defaults to weight 1 (zero log weight). Adding a
grammatical use leaves existing weights unchanged. Explicit priors remain
supported as a distribution over the entries of a spelling.

A reading starts with the sum of the log priors of its lexical senses.
A shared token contributes once. Implicit nodes have no lexical prior.
An observation contributes `confidence * affinity * specificity * importance` for each distinct
comparison in the reading. The default confidence is 1. Values in [0, 1]
scale the observation once. Zero affinity adds zero to the log weight.
These relative weights are uncalibrated.

### Choosing a subject for a read or write

Freeze the retrievable subjects before the turn. Within each history,
compare the incoming description with the subject as it stands before
the write. Use the same directional comparison as for connections and
expectations. A cleared attribute masks earlier values. An explicit
exclusion records negative evidence about the excluded value.
Only the current world supplies referenced values. A vocabulary entry alone is
not evidence of an earlier observation. An explicit heap address already
selects its subject.

For contributions $s_i$ and uncertainty $e$ (default 0.05), let
$b=\max(0,\max_i s_i)$. The current `ReferencePrior` computes

$$
u_E=e+(1-2e)b,\qquad u_N=e+(1-2e)(1-b),
$$
$$
q_N=\frac{u_N}{u_E+u_N},\qquad
q_i=\frac{u_E}{u_E+u_N}\frac{\exp(s_i)}{\sum_j\exp(s_j)}.
$$

With no existing candidate, the new-concept weight is one. At an exact
best match the new-to-existing-group odds are 1:19, independent of candidate
count. The existing group divides its weight among candidates; the odds against
one particular candidate therefore depend on that division. Peak normalization
was removed in the incremental experiment. Configure uncertainty with
`ReferencePrior(uncertainty=...)` when creating memory.

Select once for all effects on the same term. Apply the description's
modifiers to the selected subject before the predicate, whether the
subject is fresh or reused. A fresh subject inherits static definitions
and starts without edits from other subjects. Discard incompatible writes before applying evidence. Reading a question never
introduces a new subject.

### World weights

A world W fixes the interpretation and target of every input, together with
its current parent hypotheses. Its unnormalized weight is

$$
w(W)=\prod_t \lambda_t(W)\,Q_t(W)\,\exp\!\left(c_t C_t(W)\right),
\qquad P(W)=\frac{w(W)}{\sum_{W'}w(W')}.
$$

Here lambda_t includes lexical and operand-selection weights in the current
draft; Q_t is the product of existing/new concept-selection weights for that
input's distinct targets, c_t is its original
confidence, and C_t is the sum of its distinct semantic comparison contributions
and memory expectations. Concept selections use the preceding facts of that
world. This is a conditional product over inputs, not a sum of independently
scored individuals. Three inputs contribute three factors whether assigned to
one, two or three individuals. These are relative, uncalibrated weights.

In log space, each factor is `log(lambda_t) + log(Q_t) + c_t * C_t`.
The product above describes input factors before conditional outcome allocation.
In the current draft, operation and inferred-parent outcomes of one plan divide
that plan's incoming mass $U$ according to revised log weights $\ell_h$:

$$
W_h=U\frac{\exp(\ell_h)}{\sum_g\exp(\ell_g)}.
$$

This allocation is recorded in the generating input factor so reevaluation
preserves it. It is not an extra comparison or a merge of worlds. For a plan of
mass 0.6 with two equally weighted outcomes, each receives 0.3; a separate plan
of mass 0.4 with one outcome retains 0.4. The earlier peak-normalized five-assignment
example no longer describes this implementation and has been removed.

Equal facts do not combine path weights. If three paths with weights
0.3, 0.3 and 0.4 acquire identical facts, all three weights remain.
A unanimous write can be reported in `Execution.committed` while its
effects stay local to each path. Diagnostic evidence does not contribute
a second time.
An explicit observation ID prevents duplicate writes. Omitting it treats
each statement as a fresh observation.

```python
from slang_language import Engine, load_knowledge

engine = Engine(load_knowledge("datasets/spatial-world"))
engine.interact("mouse belongs in office", observation_id="observation-1")
result = engine.interact("computer-mouse home?")
for candidate in result.execution.candidates:
    print(candidate.value, candidate.weight)
```

For each requested attribute in each world, compare the descriptive
conditions of the question with visible subjects using the same directional
fit as a write. Use the reference weights above for the competing matches.
The fresh alternative here means no match. It receives the strongest
eligible reading prior. Each existing proposal retains its own reading
prior. A subject missing the requested value also supplies an unanswered
candidate. Keep the strongest proposal per value (including unanswered)
within that world. A bound address is already resolved. Explicit operation
provenance and verification still require evidence of the requested operation.

Scale each world's proposals relative to its strongest one before normalizing
the candidates across worlds for that attribute. Alternatives with the same
answer in different worlds remain separate.

For a single read, select the leading value. Tied leaders that disagree,
a leading unknown or a multi-attribute request produce no single answer.
Two separate worlds supporting the same value retain separate candidate
weights. Verification reports the weight of the strongest world satisfying
all predicates. Neither operation changes memory. The CLI exposes candidates
and pending weights with `--trace`.

### References in attributes

A field can point to a subject in the current world. Compare that subject's
description recursively, keeping its attributes local to the subject. A
value on the field's own refinement path still uses the scoped calculation
above. A reference back to an address already on the current path supplies
no further information. This does not suppress a sibling's independent path.

For multiple referenced subjects, use a maximum-weight one-to-one assignment
within each field. Match pairs by their signed overlap. Unmatched requests
retain their mass and earn no overlap. Extra candidate endpoints supply no additional evidence. Accumulate the signed overlap and resolution
of each selected pair separately before computing the outer deficit and
specificity. Do not average or multiply pair affinities in this path.
For reference coefficients a and b, multiply signed overlap by
`sign(a*b) * min(abs(a), abs(b))`, requested and compared information by
`abs(a)`, and reached information by `min(abs(a), abs(b))`. This preserves
the same shared-magnitude rule for numeric references.

## Parent hypotheses for a new description

For observed axes A, the eligible set is

`B(p) = A intersect keys(resolved_attributes(p))`.

Keep every candidate with nonempty B(p), including partial explanations. Discard
p only if a strict ancestor already explains all of B(p). A child explaining
another observed axis remains eligible alongside its partial ancestor. This is
an ancestry ordering, not a minimum-depth heuristic. Empty A generates no parent
inference. Keep a separate hypothesis with no existing parent. Observations not
explained by a parent stay on the individual; they are never discarded.

Parent inference enumerates explanations; it adds no separate score. The
selected parent conditions each input factor in the world-weight formula above.
An added observed axis searches the eligible parents again. A changed value on
an existing axis preserves the current parent choice without duplicating forks.

When a parent changes, reevaluate the recorded input comparisons and reference
multipliers under the new inheritance. Replace their previous log factors:

$$
L_{new}=L_{old}+\sum_t\bigl[\ell_t(p_{new})-\ell_t(p_{old})\bigr],
\qquad \ell_t(p)=\log\lambda_t+\log R_t(p)+c_t C_t(p).
$$

Each past input retains its own confidence, preceding facts, selected target and
eligible reference candidates. Later facts and individuals cannot enter that
input's comparison. An axis that had no applicable meaning is retained as a
zero-contribution request so that inherited meaning can make it evaluable later.
Reevaluation changes scores only; it does not replay operations or merge worlds.
Unchanged factors are reused. A no-op write still supplies an input factor;
only a repeated explicit observation ID suppresses an input.

Do not additionally compare accumulated individual descriptions with a parent.
That would score the same observations again and could reward splitting them
across individuals. Subsequent comparisons use the selected inheritance paths
and the common unknown-scale rule. There is no unknown-word-specific bonus.
