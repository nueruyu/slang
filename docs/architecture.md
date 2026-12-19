# Architecture

The three spaces describe the information available to inference, not just
optimizations. The engine estimates a concept at an unobserved time position
from explicit semantic properties, temporal associations, and alternative
possibilities. Generation repeatedly estimates the next unobserved position.

[Concept slots](concept-slots.md) describe structural composition and ordered
evidence. Structural alternatives can be inspected without recording a turn.
Prediction does not look up concrete stored answers.

## Boundaries

- `common` holds domain-independent statistics.
- `semantic` owns vectors, projections, specificity, symmetric affinity and
  directional matching (scalar and batch). `semantics` preserves old imports.
- `temporal` projects slots into weighted paths and owns alignment and layout.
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

Each observed position has a set of possible vectors. Lexical context comparisons
use all semantic resolutions while the words are still separate. Temporal
composition has its own schedule of semantic projection depths. At each
step project the constituents to the requested depth, compare nearby
elements and merge compatible groups.
A fixed number of neighboring active elements defines the window; merged
elements may refer to noncontiguous original positions. Exact memberships
and child links survive abstraction. The window can cover a larger original
time extent as the active element count falls.

Temporal knowledge defines ordered associations between semantic
axes through weighted nodes and edges. It is not a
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

Concepts omit zero coordinates. Compare active coordinates on their union
with specificity-weighted Dice. At lexical resolution only an observation of
the same concept ID can directly support an answer. Similarity remains
available for matching question context and for projected clusters.
Slot requirements retain their keys, including a requested zero.

The diagnostic `Specificity.compare` includes a virtual identity level for each concept.
Use the first comparable properties. When properties are disjoint, advance
the more specific side alone if this narrows the peak gap. Direct property
matches retain their observed specificity. The identity level does not
change pattern depths or corpus counts. Context scoring uses
`compare_profiles` instead. At each level it retains the union of axes, including one-sided
properties, after excluding duplicate shared ancestors. Lexical comparisons
include implicit identity at the finest level only.

## Ordered temporal evidence

Concept shapes supply all ordered evidence. The loader rejects the former
temporal directory and inline pattern list. The alignment kernel receives
transient paths from the shape registry. A slot's importance weights a node
and its weight describes the incoming connection in an ordered construction
or the connection to an anchor. Both default to 1 and lie in (0, 1].

Within one interpretation, compare each observed concept independently
to the axes requested by each node. A movable noun can satisfy both a
noun node and a movable noun node. Paths meet at that observation. Two
different occurrences of a noun remain distinct even with identical vectors.
Only complete positive observed paths add graph edges. An incomplete
path can still support a prediction. The focal position never supplies
evidence for itself.

The model defines edits in temporal/_alignment.py and directed connections
in temporal/_connections.py. The edit search in temporal/_search.py keeps
one placement per node and cursor in each direction. It rewards weighted
fit times prior, charges omitted node weight and charges 0.05 per internal
extra observation. It cannot skip a control boundary or the hole. This
search is approximate because placement merit differs from the final score.
Endpoint indexing and reuse live in inference/_endpoints.py.

Scoring lives in scoring/_paths.py and scoring/_support.py. Let m be the
observed cue weight, u the omitted weight and n the extra observations.
Combine weighted cue fit with link coverage (observed cues per edge).
Scale coverage once by m/(m+u+0.05n). All pattern nodes can be omitted.
An observed boundary limits traversal but can supply evidence like any
other observation, including when it is the only cue.

Average support on shared observed edges. Each branch adds its support
times one plus its continuation length. Average sibling branches. Count
extensions only outside the directly matched interval and never through
the hole. Effective length L counts positive direct cues plus half the
supported extension length. Multiply mean edge weight, mean cue prior,
structural score, target support and L/(L+0.25).

Pool paths separately per output and interpretation. Split a unit share
per cue among paths using it. Weight each path by its summed shares,
mean cue and target specificity and squared path score. Exact aliases
vote once. These coefficients are experimental.

## Context and recursive feedback

Explicit dialogue symbols separate runs of observations. The nearest lexical
run on each side of a hole supplies anchors. A recurrence may be in another
run, but it transfers support only to neighbors in its own run. Missing
observations do not create a boundary. Clusters spanning multiple lexical
runs cannot transfer support at that level.

For each observed position and sense, prefix and suffix alignments also
identify competing occurrences. Average node importance by score times
completeness. Composite anchors use mean constituent importance.
Unmatched senses keep unit importance. The trace lists all contributors.

For observed sense feedback, group the pattern matches by position, sense
and depth. Skip absent focal coordinates and unsupported surroundings.
An explicit mismatch contributes zero with its original importance.
Within one depth, average the existing pattern scores by element importance,
completeness and cue share.
Each score already includes surrounding support. Report the aggregate fit
with weights equal to surrounding support times the same weights.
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
