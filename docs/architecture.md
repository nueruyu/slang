# Architecture

The three spaces describe the information available to inference, not just
optimizations. The engine estimates a concept at an unobserved time position
from explicit semantic properties, temporal associations, and alternative
possibilities. Generation repeatedly estimates the next unobserved position.

There is no sentence-length filter, fixed composition schema, predicate/role
binding, fact assignment/query operation, or lookup of concrete stored answers.

## Boundaries

- `common` holds domain-independent statistics.
- `semantic` owns vectors, projections, specificity, symmetric affinity and
  directional matching (scalar and batch). `semantics` preserves old imports.
- `temporal` owns ordered patterns, link windows, path alignment and layout.
- `possibility` groups alternatives and bounds the frontier without knowing
  the meaning of a cell or how its members were scored.
- `scoring` combines evidence within an assignment and
  blends resolutions. Scores are relative weights, not probabilities.
- `memory` holds Knowledge and ordered observations. `language` maps forms
  to senses and back.
- `inference` orchestrates retrieval, hierarchy construction, refinement
  and acceptance. It joins lexical and temporal evidence at observed positions.
- `Engine` coordinates observation, prediction and rendering.

Use the package facades. The space dependency test excludes reverse imports.
Keep the scalar and batched versions of each comparison under parity tests.

## Computation

The Python API uses `Concept(id, vector, description="", specificity=None)`
for both lexical meanings and properties. `Knowledge.concepts` exposes the
same read-only mapping. Construct `Knowledge` and `Predictor` with the space
alone instead of passing a second concept table. Automatic specificity uses the complete positive-edge
concept hierarchy, counting each descendant once, including the concept itself.
Retrieval considers lexical meanings and the end symbol.

Each observed position has a set of possible vectors. At each temporal LOD,
project these vectors, compare nearby elements and merge compatible groups.
A fixed number of neighboring active elements defines the window; merged
elements may refer to noncontiguous original positions. Exact memberships
and child links survive abstraction. The window can cover a larger original
time extent as the active element count falls.

Temporal knowledge defines ordered associations between semantic
axes, with distance ranges and optional shared properties. It is not a
collection of concrete continuations. Query the sequence index of eligible
concepts, including concepts that have never occurred as output.

The predictor evaluates retained possibility groups from coarse to fine.
An ordered sequence supplies base support for a candidate at the hole.
Recurring semantic neighborhoods supply contextual support. The same
position-relative computation can use observed positions on either side.
Coarse support guides the refinement of context regions and output groups.
Fine evaluation feeds back into temporal merge choices and the next
pass's coarse candidate ranking within one assignment. Retain
alternative compositions within a bounded search and choose by the same
fine scoring objective. Priors and raw observations remain unchanged.

This is an initial model. Relative-order agreement and the affinity and
combination formulas are provisional. It is not a proof that these three
spaces suffice to represent every aspect of language or the world. No
learning, exact joint posterior, or general deduction mechanism is provided.

See [multiscale inference](multiscale-inference.md) for the actual equations
and limitations.

Specificity comparison includes a virtual identity level for each concept.
Use the first comparable properties. When properties are disjoint, advance
the more specific side alone if this narrows the peak gap. Direct property
matches retain their observed specificity. The identity level does not
change pattern depths or corpus counts.

## Ordered temporal evidence

Every entry has an ordered `elements` array with at least two objects.
Each has a `vector` and optional `importance` in (0, 1], defaulting to 1.
Each adjacent pair has one directed entry in `links` with inclusive
`min_distance`, `max_distance` and a `weight` in (0, 1]. Gaps cannot skip
dialogue controls. A path may explicitly match a control as an element.
The former multiplicative migration used unit strengths for inserted links.
Under averaging, initialize each such link to the original association strength.
The output marker importance of 0.1 remains provisional.

For each aligned path compute three separate quantities.

- Evaluate observed elements by agreement (one minus specificity-weighted mean squared error
  on known axes), coverage (known fraction) and specificity (specificity weighted by the mean activation of
  both sides on those axes). Average agreement over the known mass. Retain coverage
  separately. Their product gates eligibility. No known axes means no evidence.
- Average the element scores and the structural fit of the links using
  their importance. Each in-range ordered link has structural fit one.
  Out-of-range links do not align. Link importance defaults to one.
- Average link strengths (`weight`) by link importance, and lexical priors
  by element importance. These are separate confidence factors. A weak
  association stays weak even when its structure matches perfectly.

For each position, align the prefix and suffix independently, maximizing
the sum of importance times element score times prior. This is an alignment
heuristic, not exhaustive optimization of the final score. Exclude the focal
element from both the cue average and the prior average. Require positive
cue evidence meeting `minimum_agreement` before predicting a hole. Apply
the focal fit once to the surrounding structural and semantic support scaled
by the two confidence factors. The trace exposes the other elements alone
as `surroundings`, the whole alignment and the focal fit. A candidate
with no matching coordinate cannot be generated by link fit alone.

## Context and recursive feedback

Explicit dialogue symbols separate runs of observations. The nearest lexical
run on each side of a hole supplies anchors. A recurrence may be in another
run, but it transfers support only to neighbors in its own run. Missing
observations do not create a boundary. Clusters spanning multiple lexical
runs cannot transfer support at that level.

For each observed position and sense, prefix and suffix alignments also
identify competing sequence occurrences. Its element importance scales
that anchor's contribution after the similarity gate. Ties favor the larger
importance. Composite anchors use mean constituent importance.
Unmatched senses keep unit importance. The CLI trace includes the winning
occurrence's pattern, zero-based element, score, sense and position.

For observed sense feedback, group the pattern matches by position, sense
and depth. Skip absent focal coordinates and unsupported surroundings.
An explicit mismatch contributes zero with its original importance.
Within one depth, average the existing pattern scores by element importance.
Each score already includes surrounding support. Report the aggregate fit
with weights equal to surrounding support times element importance.
Average the depth scores by the resulting specificity, using equal weights
if all specificities are zero. Each depth contributes once regardless of its
pattern count. The CLI trace exposes these levels and their combined score
in `senses`. The separate choice of anchor importance and the ranking of
output completions retain their previous rules.

For feedback, blend a pair's projected affinity with the alignment of its
retained children using feedback_weight and relative information at each resolution. Compare two binary compositions in
order. A singleton compares with both children of a binary composition,
with half coverage. Recurse to observations and cache matrices per
level and cluster pair for one hierarchy. This affects the next pass's merge
scores. It does not guarantee higher answer accuracy.

All response positions use the same candidate ranking, including the end symbol.
There is no requested-axis veto, forced zero for weak input, special rejection
of empty responses, or replay of unresolved senses. Preserve the complete
observations in memory. Run `python -m evals.diagnostics` for direction and
interpretation regressions after removing those gates. The original expected
outputs remain the evaluation targets.

See [Three-space design](three-space-design.md) for design decisions and experiments.

## Output decisions and rendering

`InferencePolicy.output` contains the `OutputPolicy` thresholds, including
the former top-level `min_similarity` and `ambiguity_margin`. Assess the
retained fine candidates once per generated position after refinement.
Keep the full ranking on abstention. The decision exposes the score gap,
coverage and variance by depth and a rejection reason when applicable.

`Engine.infer` advances memory and returns concepts without rendering.
`Engine.render` realizes them and can format abstention without changing
history. `Engine.interact` composes both operations. A predicted uncertainty
concept remains ordinary vocabulary. A fallback for missing input, an
abstention or a generation limit contributes only the output boundary to
memory and never fabricates a lexical observation.

## Context agreement and coverage

Each lexical assignment has its own alignment, temporal hierarchy, feedback,
and output ranking. A quantized cell can retain several individual candidates.
It never supplies one member's pattern to another member. The assignment
beam uses fixed input priors. Lexical and composite strengths are never
rewritten. The legacy option update count is always zero.

Keep semantic comparisons in `semantic`. Keep the weighting, pooling and
normalization of evidence in `scoring`. Inference selects comparable inputs
and controls search. Put scalar and batch equivalence tests alongside the
comparison tests, and test scoring rules independently of search.

The candidate's `context_fit` reports fine agreement, coverage and comparison
specificity. Coverage includes unsupported anchors and excludes the target.
Each resolution trace has `raw_support`. The candidate's `context_support`
integrates those measurements across resolutions. A fine score and the
integrated score can differ. See [the equations](multiscale-inference.md)
for the treatment of missing evidence and the provisional assignment ranking.
