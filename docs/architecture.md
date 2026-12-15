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

Temporal knowledge defines graded before/after associations between semantic
axes, with distance ranges and optional shared properties. It is not a
collection of concrete continuations. Query an inverted index of eligible
concepts, including concepts that have never occurred as output.

The predictor evaluates retained possibility groups from coarse to fine.
A pair association supplies base support for a candidate at the hole.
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

## Ordered temporal evidence

A temporal entry can instead have an ordered `elements` array of two or more
objects with a `vector` and optional `importance` in (0, 1] (default 1).
Each consecutive gap uses the entry's inclusive distance bounds. The original
pair format retains its endpoint sharing semantics. Do not mix the formats.

At the declared depth, each element contributes (coordinate fit × lexical
prior) raised to its importance, using unit prior for the unobserved candidate.
Lower importance softens partial mismatches. Missing evidence still contributes
zero. Multiply the factors and the pattern weight. Compute best prefixes and
suffixes around every possible hole in the sequence using dynamic programming.
This avoids enumerating combinations of senses or alignments. The highest
matching member supplies the coarse group estimate. Fine scores use only each
candidate's own evidence. Pair proposals still determine the initial hierarchy.

## Context and recursive feedback

Explicit dialogue symbols separate runs of observations. The nearest lexical
run on each side of a hole supplies anchors. A recurrence may be in another
run, but it transfers support only to neighbors in its own run. Missing
observations do not create a boundary. Clusters spanning multiple lexical
runs cannot transfer support at that level.

For each observed position and sense, prefix and suffix scores also identify
the strongest complete sequence occurrence. Its element importance scales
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

### Experimental input evidence

A knowledge manifest may opt into local input expectations. Each expectation
names a positive cue axis, a side (before or after), and required axes on the
nearest comparable observation on that side of the input. It applies only if all senses of the cue carry
that axis. An explicit zero conflicts with a required property. A missing
coordinate supplies neither confirmation nor contradiction. Skip observations with no required axes. Stop at the first
observation defining any required axis, including an explicit zero. This
search is bounded by the input turn and can cross clause boundaries.

If multiple senses fully satisfy the expectations, compare their summed
coordinates on positive axes shared by every sense of another word in the
same input. Lexical prior breaks a tie. Unresolved ties and contradictions
cause abstention before continuation search. TurnResult.input_issue records
the input position, axes and tied alternatives. Raw memory keeps the input,
while inference masks its lexical positions. The mechanism does not change
the stored priors or resolve senses in later turns.

This is an opt-in experiment for small controlled vocabularies. Ordinary
statements can be ambiguous without needing a clarification. The distinction
between ambiguity that matters and ambiguity that can be ignored remains
open. The handwritten expectations require independent evaluation beyond
the diagnostic examples.
