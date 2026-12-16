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

The threshold uses agreement times coverage. For ranking, scale that
product by F(s) = 1 - 0.1 (1 - s), where s is the mean specificity on K.
The endpoint batch uses the same rule. The discount is provisional.
A 0.5 discount on both the cues and the target let highly specific end
markers outrank correct answers in the spatial experiment (0/37 correct
values). Bounding each discount at 0.1 retained 37/37. These experiments
used the same targets and thresholds. They do not establish an optimum.

An aligned pattern retains the cue fit, target fit, fit including structural
links, average strength and prior through ranking and output tracing. The
score is strength times prior times covered fit including links times
F(cue specificity) times target support. Structural links never determine
semantic specificity. The same cue and focal factors apply to input senses.
Use importance-weighted arithmetic means for the elements and links.
Keep cue coverage, agreement, specificity and association strength separate.
See the architecture document for the alignment and completion equations.

For clustering, project the elements to the current depth
and take the strongest transition between successive sequence elements.
This local proposal can be evaluated without aligning a whole sequence.

Dialogue completion and uncertainty are ordinary data-defined associations
with the dialogue/communication axes. They are provisional tendencies, not
universal language laws. There is no fixed response length in the engine.

## Local coordinates and temporal hierarchy

Projection uses a weighted mean over known coordinates. The local dense NumPy matrix contains
only relevant vectors and reachable composition/pattern coordinates. Missing
is NaN, distinct from known zero. Semantic affinity multiplies three terms. On the intersection
of known axes, compute specificity-weighted positive Jaccard and one minus the
specificity-weighted mean squared error. Scale their product by the sum of specificity on comparable axes divided by
the sum on the union of defined axes. This symmetric coverage distinguishes
two objects with different unique properties even if every shared axis agrees.
In Spatial World, chair and table share 13 of 15 axes. Their fine affinity
falls from 0.867 to 0.730. Both still project to identical coarse vectors.
Directional pattern coverage remains the fraction of requested axes known. No positive overlap yields zero. Missing axes
reduce coverage. Explicit zero participates in the error and overlap terms.
Pattern endpoints retain their explicit required-coordinate constraints.

At depth zero each observed position retains its lexical alternatives.
At each higher depth:

1. Project the current alternatives by one semantic hop.
2. Quantize alternative vectors and retain the highest-prior representative
   in each cell, with a bounded number of representatives.
3. Evaluate pairs within a window of active elements, not just adjacent pairs.
   Use the maximum of semantic affinity and applicable temporal-pattern
   compatibility. The window limits search only. Exclude the prediction hole
   and dialogue control symbols as merge boundaries.
4. Choose disjoint adjacent pairs above threshold by maximum total score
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
elements at each resolution. The covered original time extent can grow as
the element count drops. Membership and semantic summaries are provisional;
clustering can lose correlations and its representative choices are not exact.

## Candidate search and contextual support

Index candidate memberships at each element’s native semantic depth.
Align observed prefixes and suffixes around each possible hole. Candidate IDs are drawn from the
lexicon and completion symbol, not from observed outputs. Candidate retrieval
is bounded; the observed concepts receive priority under the cap, and other
eligible concepts are still considered. It is approximate and may omit a
valid candidate.

At each resolution, cluster proposed output concepts by projected coordinate
cells (individual concepts at depth zero). Score one representative per
group using the best temporal-pattern compatibility with neighboring
observations, weighted by their alternative prior. Call this base score p.

To give a particular candidate more support than another with the same
abstract properties, compare near-hole context elements with other
elements at the current resolution. For each sufficiently similar pair,
transfer support to the reference element's local neighborhood on the same
relative side as the hole is to the near-hole element. This is a generic
relative-order agreement assumption. It is invariant under reflecting the
positions and reversing the temporal associations. It does not prefer earlier
over later positions and has no vocabulary or world-specific branches.

Use distinct positions for the anchor, reference and supported observation.
For direct matches, apply the similarity threshold before weighting by the
weaker of the two interpretation strengths. At the final level, scale a direct
match by the highest specificity of a positive property shared by both sides.
Even exact repetition of a broad cue provides only weak support. This factor
stays outside the anchor weight denominator so normalization cannot cancel it.
Keep reference interpretations separate
until the observation they support is known. For each reference and supported
observation, follow retained parent choices through every coarser level.
Within one region, both children must belong to the same parent option.
An interpretation with no surviving path contributes no contextual support.

For each compatible path, multiply the match by the following factors.

- distance decay raised to the difference in nonempty lexical run indices
  from the nearest anchor run. Every word in an observation shares this
  factor. Empty runs and consecutive control symbols add no extra penalty.
- one distance penalty if the interpretations occupy separate regions.
  Repeated projections of that separation do not compound the penalty
- the weaker root strength divided by the weaker starting strength, so
  inherited strength is not multiplied again at each level

At fine resolution, a pair below the direct threshold can still contribute
through specificity (below). Its affinity times weaker strength must reach
cluster_threshold. Require a direct match along a surviving path for the
same target interpretation. A broad class match by itself could otherwise
transfer evidence from an unrelated observation.

Retain the best weighted path **per anchor position** and target option.
An option's weight is its local element importance (default one, maximum
over constituents for a composite). Normalize the sum by the total available
anchor weight, counting the largest possible importance at each position
once. Exclude the target position and anchors with no qualifying paths to any
grounded option. An anchor available elsewhere but absent for this target
contributes zero. This distinguishes a missing cue from a competing match.
Use the maximum across target options for region selection and trace display.

When selecting regions for refinement, rank by support first. Break ties by
the rarest lexical concept shared with a nearby anchor, then distance and
position. Count each region once per concept, ignoring control positions.
This preserves evidence that coarse projection can erase.

The distance model is provisional. A different composition can change
the final ranking even with the same set of active leaves; repeated coarse
separations can also attenuate relevant evidence. Comparing all compatible
retained paths adds work for ambiguous observations.

Compare supported observation alternatives with the output candidate using
semantic affinity and prior. Let g be their maximum supported affinity.
Apply a higher similarity threshold at fine resolution to distinguish
specific semantic properties.

```text
score = p * (1 + g) / 2
```

The score is the mean of pattern evidence alone and its product with
context support. It ranges continuously from p/2 to p. The default
selection floor is 0.15 on this normalized scale. Direct support from
distinct senses of one lexical occurrence can accumulate for a common
target. Repeated observations compete by maximum. A nonzero abstract association is
required; contextual recurrence modulates its strength rather than replacing
the association with unrelated evidence. In particular, the engine does
not copy a specific location by concept ID or maintain a current-location
table. Distinguishing concepts depends on their semantic coordinates.
Neighborhood recurrence can still associate unrelated observations or miss
a relevant one. This is a provisional scoring hypothesis.

Keep bounded groups and promising context neighborhoods, then expand their
members/children at the next finer level. Original lexical alternatives are
available at the leaves. The final score is recomputed at fine resolution;
coarse scores are not added again. Report detailed scores back to coarse
candidate groups as feedback. Each pass refines coarse to fine; subsequent passes use the feedback
described below. This is not exact joint message-passing or convergence of
a global probability field.

## Specificity across semantic levels

An axis can specify `specificity` in [0, 1]. Otherwise estimate it from
positive coverage over the configured semantic levels as
`1 - log(max(1, coverage)) / log(max(2, concept_count))`. Count a concept
once per axis. This estimate depends on vocabulary and projection depth.

At each level compute each vector's highest specificity among positive
coordinates **before** looking for shared properties. The reference peak
is the lower of the two maxima. For peaks 0.9 and 0.5, both sides are
compared around 0.5. Zero peaks provide no positive evidence.

For a shared property of specificity s near peak p, use a continuous falloff:

```text
proximity = min(s, p) / max(s, p)
weight = min(s, p) * proximity
fit = min(a, b) * (1 - (a - b)^2)
affinity = sum(weight * (weight * fit)) / sum(weight)
```

Weight controls both the strength attainable by one match and its share of
the mean. Missing coordinates and joint zeros supply no evidence. A known
zero opposite a positive contributes zero fit with its weight. Use only the finest comparable
level, excluding shared ancestors of more
specific comparisons to avoid repeated credit. No surviving weight gives
zero. These choices are provisional and only affect contextual alignment.

## Iterative refinement of temporal possibilities

Lexical and composite possibilities use the same representation: semantic
vector, immutable prior, current support, and exact lexical sources.
A composite additionally references its constituent possibilities. A
quantized cell may retain multiple interpretations, within the same bounded
frontier. The model no longer commits irreversibly to the first temporal
composition: all eligible pair proposals within the window are retained as
compact merge candidates. Each evaluated hierarchy is one compatible
configuration; alternative configurations can reuse the same observations.
A proposal is not an asserted world fact.

Evaluate the constituent pairs at their next finer resolution with the same
semantic affinity and temporal association operator, preserving their
native pattern depths. Re-rank evaluated merge proposals with

```text
c = (1 - feedback_weight) * coarse_information
d = feedback_weight * detailed_information
new_estimate = (c * coarse_estimate + d * detailed_compatibility) / (c + d)
```

Use the original policy interpolation when both masses vanish.
Vector information is the activation-weighted mean specificity of its
positive coordinates. Coarse anchor pairs use the weaker vector's
information. For merge proposals use the weaker side's best available
information. For output groups use the representative and the best
visited descendant, each scaled by the corresponding target coverage.

An unevaluated proposal keeps its original estimate. If the next
configuration repeats one already evaluated, revisit the most overestimated
merge by excluding that choice in the next bounded pass. The other merges
or unmerged alternatives remain available. This is approximate local
configuration search, not enumeration of all partitions.

For competing lexical or composite interpretations, compare each option
with disjoint neighbors at the same resolution. Multiply conditional
agreement by coverage, specificity of the compared coordinates and the
neighbor's original prior. Pass this external evidence down to the exact
child options. Use the strongest available path, including local evidence;
do not sum repeated projections. A single retained option needs no relative
reweighting. Sequence evidence uses the same prior update, with specificity
of the surrounding cues and a leave-one-out alignment.

```text
strength = prior * (1 - feedback_weight * (best_support - support))
```

The absolute gap preserves the effect of weak or abstract evidence.
Use the immutable prior at each pass. The smaller of the sequence and
hierarchy estimates limits the effective strength. Merge refinement
continues to use child alignment separately.

At each iteration the coarse output group estimate incorporates the best
known detailed member score, with unvisited members retaining their
coarse estimate. The predictor starts from the original retrieved candidates,
allowing a different coarse group to survive. Fine scores are recomputed,
not repeatedly added. Choose the explored configuration with the highest
fine candidate score, breaking ties using mean detailed merge compatibility.
This objective is provisional: maximizing support does not guarantee the
correct interpretation. The process does not solve a calibrated joint
posterior or guarantee convergence. Context outside the hard context limit
remains inaccessible.

The default is one additional feedback iteration; set
`--feedback-iterations 0` for a single-pass comparison or increase it for a
larger bounded search. The trace records the evaluated layouts, estimates,
detailed merge scores, updated option count and selected iteration.

## Costs and limitations

For N observed positions, L abstraction steps, at most K alternatives per
coarse cluster, window size W and local dimension D, clustering examines at
most O(L N W) cluster pairs, each with up to K^2 vector comparisons.
Context support compares at most W near-hole elements with the retained
context regions, and examines bounded local neighborhoods. Candidate
matching additionally depends on the number of retrieved candidates and
patterns. Fine lexical alternatives are not capped by the coarse beam.
Each additional refinement pass repeats hierarchy construction and scoring,
and evaluates detailed compatibility of selected pairs and ambiguous options.
Sorting, coordinate materialization and the trace also cost time. A shrinking
hierarchy may reduce the number of evaluations, but neither geometric
shrinkage nor linear whole-inference time is guaranteed.

This first experiment does not learn temporal patterns, handle arbitrary
unknown spellings, model distributions over whole sequences, or optimize
for exact global interpretation. It uses a bounded context window and
heuristic output selection. The pattern index is built over the lexicon;
broad endpoints and many patterns may need more efficient postings later.
Recency compares lexical runs symmetrically across the hole. The
current associations support short answers; long natural language
generation remains unverified.

The trace includes each candidate's base pattern score, supporting pattern
ID and contextual support, actual cluster memberships, active region
indices and fine feedback. Use it to inspect the actual calculations.

```sh
uv run slang examples/minimal-world/knowledge.json --trace
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.run datasets/spatial-world
```
