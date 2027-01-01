# Scoring

See [domain terminology](terminology.md) and the [possibility-evaluation
boundary](possibility-evaluation.md).

Scores compare interpretations that can execute. A high score cannot
repair a missing required operand or authorize an incompatible update.

## Semantic comparisons

The [conceptual model](conceptual-model.md#what-a-concept-inherits)
defines attributes and inheritance. [Projection and arithmetic](architecture.md#computing-meaning)
serve different purposes from the comparison described here.

The same directional comparison applies to whole concepts, slots and operation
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

The same directional comparison supplies contributions for concept selection,
explicitly weighted connections and comparisons with remembered attribute values.
Only facts preceding the input in its selected world can supply memory evidence.
A forwarding connection supplies no extra comparison unless explicitly requested.

## Relative weights

Weights rank complete compatible interpretations. They are not calibrated
probabilities. Each input occurrence contributes once, and each world's facts
remain independent. The relation factors and normalization rules are defined in
[possibility evaluation](possibility-evaluation.md).

### Choosing a subject for a read or write

Let $x$ be the input's description and $m_i$ an eligible existing concept in
worldline $z$. Compare their meanings using the common contribution:

$$
s_i=C_z(x,m_i)=A_z(x,m_i)D_z(x,m_i).
$$

For these contributions and uncertainty $\epsilon$, define

$$
x_i=\max(0,s_i),\qquad m=\max_i x_i,
$$
$$
q_i=\epsilon+(1-2\epsilon)x_i,\qquad
q_N=\epsilon+(1-2\epsilon)(1-m).
$$

Each existing candidate receives its own $q_i$. Every new-concept alternative
receives $q_N$. There is no exponential conversion or division among existing
candidates. With no existing candidate, the new factor is one. The current
experimental uncertainty is 0.05.

For an exact match, the existing factor is 0.95 and the new factor is 0.05.
Adding another exact match leaves all these raw factors unchanged. It changes
their final normalized shares because there are more complete alternatives.
Nonpositive contributions have the uncertainty floor and make the new factor
largest. The new-versus-best-existing odds depend on match quality, not count.

Selection is conditioned on the input's description. Input confidence does not
scale these factors: they distinguish existing and new concepts, rather than
measure how strongly the input supports a preceding state.

A term used by several effects is selected once. Its modifiers apply to the
selected subject before the predicate. A new subject starts from its definition
without facts from other individuals. A question's new alternative means an
unanswered request; questions do not create subjects.

### Comparing input premises with memory

An input can supply evidence about the selected subject's preceding state.
Compare that premise with each worldline's own remembered values to update
the world's weight. The operation definition specifies which value is a premise.

For distinct premise $k$, let $v_k$ be its input value and $u_{k,j}$ the values
remembered on the selected subject's corresponding attribute before this input.
Use the same semantic contribution as concept selection:

$$
t_{k,j}(z)=C_z(v_k,u_{k,j})=A_z(v_k,u_{k,j})D_z(v_k,u_{k,j}),
\qquad t_k(z)=\max_j t_{k,j}(z).
$$

An empty set of remembered values gives $t_k=0$. For input confidence $c$,
the memory-comparison factor is

$$
r_{\mathrm{memory}}(z)=\exp\left(c\sum_k t_k(z)\right).
$$

For `cup move from kitchen to garden`, concept selection compares `cup` with
each remembered candidate. The premise comparison then compares `kitchen`
with the selected cup's preceding location. A world where it was in the kitchen
receives more support than one where it was elsewhere. Both worlds remain
possible and the operation updates the selected cup's location to `garden`.
The bundled movement and transfer definitions declare this source comparison;
an ordinary `cup is red` statement declares no such comparison.

Confidence controls how strongly the premise supports a world. With $c=0$ the
factor is one. A perfect comparison supplies $e^c$; no remembered value supplies
one. Concept selection and premise evidence retain their separate linear and
exponential transformations because they serve these different purposes.

### World weights

The implemented raw weight has the form

$$
W(z)=\prod_t L_t(z)R_t(z)Q_t(z)\exp(c_t C_t(z)).
$$

Here $L_t$ is the input's supplied lexical weight, $R_t$ its relation factor,
$Q_t$ the product of its distinct concept-selection factors, and $c_t$ its input
confidence. $C_t$ is the sum of distinct explicit comparison contributions and
the remembered-value contributions $t_k$ defined above. The memory portion of
the exponential is therefore exactly $r_{\mathrm{memory}}$. Explicit comparisons
add their semantic contributions multiplied by any declared importance.

Operation outcomes and parent hypotheses retain their evaluated raw weights.
There is no fixed incoming mass redistributed between outcomes. If their raw
weights are 0.6, 0.6 and 0.4, final normalization gives 0.375, 0.375 and 0.25.
Equal facts do not merge paths. Reusing stored evidence does not count it twice.

### Answers

For each question interpretation, compare its description with remembered
subjects using the same concept-selection factors as writes. Preserve every
candidate, including unknown answers and distinct subjects returning the same
value. A known subject address needs no new concept selection.

Multiple read operations and numeric description outcomes retain the
interpretation's raw weight. They do not divide it by their count. Normalize
only the final evaluated answer alternatives. A leading unknown or tied leaders
with different values leave a single-answer request unresolved. Verification
requires the whole requested proposition in one world and uses the strongest
satisfying world, not a sum across incompatible worlds. Neither operation
changes memory.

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

$B(p)=A\cap\operatorname{axes}(p)$, including inherited declarations.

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

When a parent changes, reevaluate the recorded input comparisons and concept-selection
factors under the new inheritance. Replace their previous log factors:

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
