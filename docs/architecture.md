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
Lower importance softens partial mismatches. A missing required coordinate supplies no positive
completion evidence. Multiply the factors and the pattern weight. Compute best prefixes and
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
being assessed. A sequence cannot silently skip a dialogue control.
The authored gap bounds still apply. Legacy pair patterns retain their
positive affinity for clustering and completion.

Within a sequence element the expected coordinates form a conjunction.
For the known subset use the same worst squared error as endpoint
membership, mapped to signed agreement by subtracting twice that error
from one. Coverage is the fraction of required axes defined. With no
comparable coordinate, agreement is undefined and coverage is zero.

For element importance w, signed agreement s and coverage c, pool known
mass as sum(w * c), signed mass as sum(w * c * s) and total mass as sum(w).
Sequence agreement is signed mass divided by known mass and sequence
coverage is known mass divided by total mass. This distinguishes missing
evidence from opposing evidence that cancels out. Complete positive matches
compete for anchor importance using signed mass divided by total mass,
the pattern weight and the importance-adjusted priors.

For each observed sense, compare its own signed score (s * c) weighted
by the pattern weight and the independently aligned prefix and suffix
support. Keep the best explanation per sense. Relative positive support
scales the lexical prior before hierarchy construction. The temporal
feedback loop can further restrict the resulting strengths. Unobserved
properties do not make a sense incompatible.

When the first selected response is the end symbol, examine the latest
input in the selected hierarchy. Abstain if all alternatives at a position
conflict beyond the configured threshold, or if multiple supported senses
remain competitive. The ratio compares the competing leaf strength to the
strongest one. Shared positive coordinates with other words in the same
input break ties. A nonempty answer can survive an ambiguous input.
The raw memory retains rejected text and later inference masks its positions.

The CLI exposes `--conflict-threshold` (default 0, strict negative evidence)
and `--ambiguity-ratio` (default 1, exact ties). Use `--trace` to inspect
individual signed fits, sequence fits and the decision. This local search
retains the best prefix and suffix. It does not enumerate globally
consistent combinations of every lexical interpretation.
