# Architecture

The three spaces describe the information available to inference, not just
optimizations. The engine estimates a concept at an unobserved time position
from explicit semantic properties, temporal associations, and alternative
possibilities. Generation repeatedly estimates the next unobserved position.

There is no sentence-length filter, fixed composition schema, predicate/role
binding, fact assignment/query operation, or lookup of concrete stored answers.

## Boundaries

- `slang.semantics` owns the concept registry in `SemanticSpace.concepts`,
  sparse vectors referencing those concepts, projections, local NumPy
  operations, temporal pairs and sequences.
- `slang.language`: lexical senses, priors, tokenization and surface realization.
- `slang.memory`: ordered input/output positions and dialogue control symbols.
- `slang.inference`: sparse pattern endpoint index, windowed temporal clustering,
  possibility groups, contextual support, pair compatibility, refinement.
- `Knowledge` and `load_knowledge`: load and validate the data.
- `Engine`: append input candidates, request predictions, realize output
  concepts, and record emitted output.
- `slang.cli`: inspect actual candidate scores and refinement traces.

## Computation

The Python API uses `Concept(id, vector, description="", specificity=None)`
for both lexical meanings and properties. `Knowledge.concepts` exposes the
same read-only mapping. Construct `Knowledge` and `Predictor` with the space
alone instead of passing a second concept table. Only lexical meanings and
dialogue symbols form the observation population for specificity estimates.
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
Fine evaluation feeds back into temporal merge choices, lexical/composite
possibility strengths, and the next pass's coarse group ranking. Retain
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
For migration, assign the earlier sequence weight to the last link and
unit strength to preceding links. The authored output marker importance
of 0.1 is provisional. Its two gaps are independently bounded, so the
allowed total span can differ from that of the former single gap.
Topic variants are separate paths with ordinary graded coordinates.

At the declared depth, each element contributes (coordinate fit × lexical
prior) raised to its importance, using unit prior for the unobserved candidate.
Lower importance softens partial mismatches. A missing required coordinate supplies no positive
completion evidence. Multiply the factors and the product of link weights. Compute best prefixes and
suffixes around every possible hole in the sequence using dynamic programming.
This avoids enumerating combinations of senses or alignments. The highest
matching member supplies the coarse group estimate. Fine scores use only each
candidate's own evidence. Neighboring sequence elements supply binary merge proposals.

## Context and recursive feedback

Explicit dialogue symbols separate runs of observations. The nearest lexical
run on each side of a hole supplies anchors. A recurrence may be in another
run, but it transfers support only to neighbors in its own run. Missing
observations do not create a boundary. Clusters spanning multiple lexical
runs cannot transfer support at that level.

For each observed position and sense, prefix and suffix alignments also
identify competing sequence occurrences. Its element importance scales
that anchor's contribution after the similarity gate. Ties favor the larger
importance. Composite anchors use the maximum constituent importance.
Unmatched senses keep unit importance. The CLI trace includes the winning
occurrence's pattern, zero-based element, score, sense and position.

For feedback, blend a pair's projected affinity with the alignment of its
retained children using feedback_weight. Compare two binary compositions in
order. A singleton can match either child of a binary composition, counting
the unmatched child as zero. Recurse to observations and cache matrices per
level and cluster pair for one hierarchy. This affects the next pass's merge
and option scores. It does not guarantee higher answer accuracy.

### Signed evidence for observed sequence elements

The same ordered sequence can predict a hole and evaluate an observed
element. The prefix and suffix must match independently of the element
being assessed. Average the squared errors on known expected coordinates. Signed agreement
is one minus twice this mean. Coverage is the fraction of expected axes
defined. With no comparable coordinate, agreement is undefined and
coverage is zero. Membership is coverage times (1 + agreement) / 2.
A prospective completion requires the importance-weighted membership of
the observed elements to meet `minimum_agreement`. This prevents a single
generic property from activating a response when the rest is missing.
Missing evidence alone cannot establish a contradiction in observed input.

For element importance w, signed agreement s and coverage c, pool known
mass as sum(w * c), signed mass as sum(w * c * s) and total mass as sum(w).
Sequence agreement is signed mass divided by known mass and sequence
coverage is known mass divided by total mass. This distinguishes missing
evidence from opposing evidence that cancels out. Complete positive matches
compete for anchor importance using signed mass divided by total mass,
the product of link weights and the importance-adjusted priors.

For each observed sense, compare its own signed score (s * c) weighted
by the product of link weights and the independently aligned prefix and suffix
support. Prefer the finest applicable depth, then the best explanation per sense. Relative positive support
scales the lexical prior before hierarchy construction. The temporal
feedback loop can further restrict the resulting strengths. Unobserved
properties do not make a sense incompatible.

When the first selected response is the end symbol, examine the latest
input in the selected hierarchy. Abstain if every sense of a position
has observed evidence but none has positive signed fit, or if multiple supported senses
remain competitive. The ratio compares the competing leaf strength to the
strongest one. Shared positive coordinates with other words in the same
input break ties. A nonempty answer can survive an ambiguous input.
Memory retains all observations. Unsupported positions have zero grounding
strength for this prediction. Later predictions reassess the complete input.
For ambiguous statements the engine records the
competing senses at every unresolved position. Before emitting a content
token it holds each of those positions to one sense at a time, recomputes
sequence evidence and reranks the retained fine candidates. Disagreement
or abstention in a branch causes abstention. This reuses the selected
hierarchy, active regions and candidate frontier. A pruned candidate or
alternative layout cannot be recovered by this check. It does not search
joint assignments of several ambiguous words.

The CLI exposes `--minimum-agreement` (default 0.7, inclusive) and
`--ambiguity-ratio` (default 1, exact ties). The former gates completion cues only. Use `--trace` to inspect
individual fits, competing senses and their proposed answers.

See [Three-space design](three-space-design.md) for design decisions and experiments.
