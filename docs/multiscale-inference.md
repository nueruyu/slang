# Three-space inference with temporal patterns

## Objective

Estimate a concept at an arbitrary time position, using explicit semantic
properties, temporal relationships and possibilities. Dialogue generation is
one application, not a separate reasoning algorithm. No concrete dialogue
examples, fixed sentences, subject/object roles or hand-written answer
substitution are used by the predictor.

## Temporal knowledge

All patterns use [ordered elements](architecture.md#ordered-temporal-evidence).
For requested axes R and known overlap K, agreement is one minus the
specificity-weighted mean squared error on K. Coverage is |K| / |R|.
An empty overlap has undefined agreement and no support. A nonempty
overlap with zero total specificity uses uniform error weights and reports
zero specificity. An explicit zero remains an observation.

Scalar and batched endpoint scores use agreement times coverage.
Specificity weights comparisons and later integration. It does not
discount a single endpoint's score.

Each alignment retains its cue fit, target fit, structural fit, edge
strength, prior and matched length. See the architecture document for
the edit costs, connected evidence and per-candidate pooling equations.

For local clustering, project nodes to the current depth. Pool semantic
affinity and positive transition scores by their own strength (sum of
squares divided by sum, zero when empty). Discount transitions by
1/(1+0.05n) for n intervening positions. This local proposal can be
evaluated without aligning a whole sequence.

Dialogue completion and uncertainty are ordinary data-defined associations
with the dialogue/communication axes. They are provisional tendencies, not
universal language laws. There is no fixed response length in the engine.

## Local coordinates and temporal hierarchy

Stored concept vectors omit zeros. Projection averages contributions from
active coordinates. A missing observation or a missing request is distinct
from an inactive coordinate. The local matrix also represents requests,
so it retains the ability to encode missing cells separately.

For symmetric concept affinity, let U be the union of active axes after
excluding redundant shared ancestors. Read absent values as zero. For
specificities s and activations a and b, compute weighted Dice:

    mass = sum(s[i] * (a[i] + b[i]) for i in U)
    affinity = 2 * sum(s[i] * min(a[i], b[i]) for i in U) / mass

An empty or zero-weight union supplies no support. A one-sided coordinate
affects the denominator. Adding any number of shared zeros has no effect.
Directional matching against a request retains its own coverage calculation.

### Selecting resolutions

`semantic_levels` is the greatest lexical projection depth, starting at zero.
`temporal_projections` lists the semantic depth used at each temporal merge
step. The default advances by one until the maximum. An empty tuple
disables temporal merges while retaining multiscale lexical matching.
The schedule can repeat depths or skip ahead. It cannot undo a projection.

For example, `--levels 2 --temporal-projections 0 1 1 2` gives four merge
steps. The first retains the initial features and the third retains depth
one. Composition, feedback, candidate projection and trace use the same
schedule. Trace `depth` indexes temporal steps and `semantic_depth` names
the candidate projection. The lexical step compares anchor profiles at
all configured semantic depths. Each composite uses its scheduled depth.

## Discrete interpretations

Expand the ambiguous lexical positions inside the context window before
alignment. Bound partial assignments by the product of their original
priors using the existing beam width. Sorting concepts by ID gives a
deterministic tie break. This cap can discard a valid interpretation.
There is no independent possibility hierarchy.

For each retained assignment run pattern matching, temporal composition,
context transfer and refinement in isolation. Missing focal coordinates
can still have observable surroundings when a competing sense matches.
Such a focal position never participates in the alignment of a neighbor.
A temporal composition carries the product of the children's fixed priors.
The combined vector describes constituents of the same interpretation.

1. Project each constituent by the scheduled number of semantic hops.
2. Enumerate pairs within the active window, excluding spans that touch
   the hole or a dialogue boundary before scoring. Batch independent
   single-option comparisons and preserve full matrices for multiple options.
   Pool semantic affinity and applicable transitions as above. The window limits search only. Exclude the prediction hole
   and dialogue control symbols as merge boundaries.
3. Choose disjoint adjacent pairs above threshold by maximum total score
   over prefixes. Permit nonlocal associations in remaining unoccupied gaps.
   Apply the ordered maps and average the projected leaf contributions by
   matched sequence importance (unit by default). Missing coordinates add no
   mass. A known zero participates. Reproject leaves at each depth to avoid
   weighting a subtree as a single token.
   Retain exact original positions and child references. Carry unmatched
   elements forward.

This is a data-dependent hierarchy of possibly noncontiguous clusters. It
does not force a fixed reduction ratio, partition the input into fixed
sentences or discard temporal order. The window size is measured in active
elements at each resolution. The covered original time extent can grow as the element count falls.

## Candidate search and contextual support

Index candidate memberships at each element’s native semantic depth.
Align observed prefixes and suffixes around each possible hole. Candidate IDs are drawn from the
lexicon and completion symbol, not from observed outputs. Candidate retrieval
is bounded and the observed concepts receive priority under the cap, and other
eligible concepts are still considered. It is approximate and may omit a
valid candidate.

Quantization limits the number of search cells at coarse depths. Score
each candidate using its own projected vector and its own completion.
Members of a retained cell advance together, even when they share a vector.

Use distinct positions for anchor, reference and target. Follow the unique
chain of parents for this assignment. Charge a separation once and apply
run distance decay. Exact lexical matches use identity information.
Compare each pair of lexical anchors and references at matching semantic
depths. At each level use symmetric affinity including union coverage as
defined above. Weight it by comparison specificity. Return the weighted
mean affinity and mean specificity over measured levels. Their product
is the mean support, with explicit disagreement contributing zero and
missing comparisons omitted. Exact lexical identity uses the concept's
own specificity. Anchor comparison has no fallback threshold. Candidate
retrieval and acceptance keep their existing thresholds.

Only requested pairs are evaluated. Each predictor reuses symmetric
comparisons through a bounded least-recently-used cache (32,768 pairs).
Cache misses with common columns are batched for each projection.

When selecting regions for refinement, rank by support first. Break ties by
the rarest lexical concept shared with a nearby anchor, then distance and
position. Count each region once per concept, ignoring control positions.
This preserves evidence that coarse projection can erase.

For each target keep the strongest recurrence of each individual anchor.
Sum each transferred match times its specificity and anchor importance.
Divide by the sum of importances of all requested anchors except the
target, including those with no match anywhere. Dropping a match cannot
increase support for a fixed set of requested anchors.
An isolated perfect match with specificity 0.4 therefore contributes 0.4
before decay. Report agreement separately as a specificity-weighted mean
and coverage against all requested anchors. For lexical candidates, match
observations by concept ID only. Pool repeated occurrences using the mean
of anchor and concept specificity. At coarser resolutions match projected
groups by affinity. A positive overlap below the cluster threshold counts
as a measured zero there.
Pool raw resolution scores once by their comparison specificity, ignoring
missing measurements. Use equal votes when all measured specificities are
zero. Feedback estimates affect search only. A projection may still change
context support when word order changes the cluster layout.

Let p be the pooled pattern score and g the integrated context support.
```text
score = p * (1 + g) / 2
```

The score is the mean of pattern evidence alone and its product with
context support. It ranges continuously from p/2 to p.
The selection floor and ambiguity margin remain configurable.

## Specificity across semantic levels

For an axis without an explicit value, count all distinct descendants
including itself over positive edges of the entire concept graph.
Let N be the number of stored concepts. A virtual root has depth zero
and specificity zero. Each stored concept is one level below its deepest
parent, so top-level concepts have depth one. Count each descendant once
even when several paths reach it.

    by_depth = 1 - 0.8 ** depth
    by_share = 1 - sqrt(count / N)
    specificity = (by_depth + by_share) / 2

Every child is deeper and has a smaller subtree than each parent, so both
terms increase along every edge for automatic weights. Explicit overrides
remain independent. The depth term reduces sensitivity to unrelated vocabulary
growth, but inserting intermediate nodes can change both terms. Hierarchy
depth is independent of the number of projection levels used by inference.

For the separate first-overlap diagnostic, compute each vector's highest specificity among positive
coordinates to align otherwise disjoint levels. When advancing just one
side brings the two peaks closer, move the more specific side first.
Use the first comparable level and exclude redundant ancestors.

For lexical comparisons only, add the concept itself with activation 1
to its finest properties. Use this for anchor comparison and lexical diagnostics.
Do not store identity edges or project them into higher levels.
Two names with identical properties can still represent different observations.

Within a comparison, omit an equally activated positive ancestor when
both sides activate a shared descendant. Retain explicit conflicts,
one-sided axes and the common parent of distinct siblings. Apply the same
rule to vector information by comparing the vector with itself.
This exclusion is local to one resolution. Pool levels as before.

For symmetric comparison specificity, weight shared active axes by
the arithmetic mean of their activations. One-sided coordinates lower
affinity without providing shared specificity.

## Iterative refinement of temporal possibilities

Blend a pair's affinity with the alignment of its ordered children.
Use shared comparison information at each resolution.
```text
c = (1 - feedback_weight) * coarse_information
d = feedback_weight * detailed_information
new_estimate = (c * coarse_estimate + d * detailed_compatibility) / (c + d)
```

Use the original policy interpolation when both masses vanish.

Each coarse output candidate can use its own earlier fine score to
guide retrieval. The final context blend consumes raw measurements only.
The predictor starts from the original retrieved candidates,
allowing a different coarse group to survive. Fine scores are recomputed,
not repeatedly added. Choose the explored configuration with the highest
fine candidate score, breaking ties using mean detailed merge compatibility.
The search objective is provisional. Higher support does not guarantee the
correct interpretation. The process does not solve a calibrated joint
posterior or guarantee convergence. Context outside the hard context limit
remains inaccessible.

The default is one additional feedback iteration. Set
`--feedback-iterations 0` for a single-pass comparison or increase it for a
larger bounded search. The trace records the evaluated layouts, estimates,
detailed merge scores, updated option count and selected iteration.

At the output boundary compare complete assignments by the top continuation
score times mean observed sense support across ambiguous positions.
Positions with no measured support contribute no mass to the numerator.
When all paths have zero support, compare the continuations directly.
Abstain on tied conflicting choices. This provisional comparison never
updates a prior or modifies a candidate's score. Inspect each assignment
via Prediction.alternatives. A missing pattern for one observation can
still let an inconsistent interpretation outrank a consistent one.

## Costs and limitations

Multiply the per-assignment cost by the number of retained assignments.
For N observed positions, L abstraction steps, at most K alternatives per
coarse cluster, window size W and local dimension D, clustering examines at
most O(L N W) cluster pairs, each with up to K^2 vector comparisons.
Context support compares at most W near-hole elements with the retained
context regions, and examines bounded local neighborhoods. Candidate matching also depends
on the number of retrieved candidates and patterns.
The same beam width bounds lexical assignments and output cells.
Within one lexical assignment, refinement reuses projected nodes and raw
pair estimates for an identical sequence of lower-level layouts. Feedback,
exclusions and layout selection are reapplied on every pass. A changed
layout invalidates reuse above that step. Detailed evaluation follows only
the selected pairs and their aligned child pairs. No hierarchy is shared
between predictions or competing lexical assignments.
Sorting, coordinate materialization and the trace also cost time. A shrinking
hierarchy may reduce the number of evaluations, but neither geometric
shrinkage nor linear whole-inference time is guaranteed.

This first experiment does not learn temporal patterns, handle arbitrary
unknown spellings, model distributions over whole sequences, or optimize
for exact global interpretation. It uses a bounded context window and
heuristic output selection. The pattern index looks up concepts by depth and known axis, including
explicit zeros. Identical endpoints share fit tables. Candidates with identical
endpoint fits share a pooled result. Broad endpoints can still cover the full lexicon.
Recency compares lexical runs symmetrically across the hole. The
current associations support short answers; long natural language
generation remains unverified.

The trace includes each candidate's base pattern score, contributing pattern
IDs and weights and contextual support, actual cluster memberships, active region
indices and fine feedback. Use it to inspect the actual calculations.

```sh
uv run slang examples/minimal-world/knowledge.json --trace
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.run datasets/spatial-world
```
