# Initial implementation architecture

Exhaustive inference is the reference implementation. An optional semantic LOD
strategy evaluates groups of lexical senses before expanding their members.
The multiscale strategy adds a dynamic temporal hierarchy and local matrix
operations without a sentence-wide Cartesian product.

## Boundaries

- `slang.semantics`: axes, coordinates, concepts, structured expressions, and
  numeric abstraction, local matrix operations, ordered axis projections and
  a sparse background index. It does not depend on language, inference or memory.
- `slang.language`: tokenization and lexical senses; independent of the world.
- `slang.inference`: data-defined composition slots, candidate enumeration,
  scoring, semantic group refinement, temporal hierarchy, local composition,
  score propagation and canonical realization using those slots.
- `slang.memory`: generic single-valued relation assignment and lookup, with
  observation history, an index of composed observation vectors, and a trace
  of the operation.
- `Knowledge` and `load_knowledge`: assemble and validate editable JSON model
  data. `Engine` coordinates interpretation, evaluation and generation.
- `slang.cli`: terminal interface and presentation of actual inference traces.

Packages expose public types through their facades; private implementation
modules begin with an underscore. There are no external service ports yet.

## Concept identities and coordinates

A concept has an explicit identifier and a vector. A surface word maps to
one or more concept identifiers with lexical priors. A concept and a word are
not interchangeable: multiple words may denote the same concept.

An axis has an identifier, a description and a vector describing its associations
with other axes. Both concepts and axes are represented using the same sparse
`SemanticVector` value type. Missing coordinates differ from known zeros.
All current coordinates are finite numbers in [0, 1]. Individual axes need not
represent probability.

Positive axis associations form a directed acyclic graph. There is no separate
category class and no single global depth assigned to a concept or axis. A
specific vector can be abstracted along all its positive associations at once.

## Abstraction

One hop maps a vector to its parent axes using max-product projection:

```text
coarse[j] = max_i (association[i, j] * fine[i])
```

Only known source coordinates and positive associations participate. An absent
parent with no known contributing source is omitted; an explicit zero can
produce an explicit zero. Roots have no further parent. Repeated projection
stops when no further coordinates remain. NumPy performs the numeric
projection and squared-error operations. For LOD search, repeated projection
retains terminal axes rather than discarding them at deeper resolutions.

Max-product is a provisional choice, not a learned or universal semantic law.
It avoids summing overlapping evidence and retains bounded values. It loses
information and does not imply logical inclusion. Different axes may ultimately
require different aggregation semantics.

## Interpretation and scoring

Given known word boundaries, enumerate the Cartesian product of lexical senses
and all composition rules of the appropriate length. Rules are model data.
Slots specify target coordinates and either bind a semantic argument or specify
a canonical concept for generation. These are deliberately limited, ordered
composition schemas; they are not a general grammar.

A slot's fine error is the mean squared error across its requested coordinates,
with an explicit unit error for missing information. Its coarse error is the
mean of the errors at successive abstractions of the target and the candidate.
If no coarser level exists, use the fine error. Combine the two with a configurable
weight, then sum the resulting slot errors and apply the semantic weight.
Add the log lexical priors and subtract the penalty. Optional data-defined
relations also penalize squared coordinate differences between two bound roles.
Unlike independent slot scores, these terms depend on their combination.

A candidate is eligible only if each slot's fine error is within the configured
bound. Distinct compatible meanings tied within the ambiguity margin produce
no selected interpretation. These are heuristic scores; they are not calibrated
posterior probabilities. Coarse and fine features are correlated and their
weights should be evaluated empirically.

The reference search evaluates all eligible-length combinations without pruning.
The optional LOD search first projects candidate senses, groups nearby projected
vectors, evaluates combinations of group representatives, and retains a bounded
frontier. Each retained region is regrouped at the next finer depth. At the final
resolution both strategies use the same detailed scoring and selection.
See [semantic LOD search](lod-search.md) for that algorithm and limitations.

## Multiscale inference

The experimental strategy constructs local coordinates from input senses,
applicable rule targets, relation axes, reachable composition axes and bounded
background retrieval. It projects senses at all configured semantic depths.
A greedy adjacent agglomeration creates a temporal hierarchy from the coarsest
vectors. At each depth, local compositions are batched, clustered and scored;
inside scores flow up and outside context flows down. Retained leaf memberships
restrict the following depth. Fine scores are also reported against coarse
derivations, and an empty fine frontier can trigger one wider retry.

The main concepts are `CompositionProjection`, `LocalSemanticSpace`,
`BackgroundEntry` / `BackgroundIndex`, and `MultiscaleSearchPolicy`. Internal
span and possibility-group types are private to inference. See
[multiscale inference](multiscale-inference.md) for the exact objective,
representation and complexity limits.

## Evaluation and generation

The initial memory stores a single current value per (relation, subject) and
keeps assigned observations separately. Evaluation rules map a predicate to
assignment or query using named argument roles. The engine knows neither the
example vocabulary nor the effects of movement. Those are defined in JSON.

Generation selects the first composition rule whose predicate and set of bound
roles match the expression, and selects canonical surface forms from the
lexicon. This provides a simple round-trip baseline rather than probabilistic
generation.

## Limitations

- Word boundaries, ordered slot schemas, axis associations and rules are supplied.
  Learning, typo correction, omission handling, unrestricted compositional
  parsing, and probabilistic world beliefs are not yet implemented. Multiscale
  composition and background similarity are experimental; neither replaces
  the ordered rule schemas or establishes the truth of an observation.
- Origins are retained in the interpreted movement expression but not checked
  against current memory in this experiment. Partial movements without a
  destination are unsupported and cannot mutate memory.
- The initial model has single-valued current facts; it does not model
  simultaneous events, time intervals, or alternative worlds.
- Scores are heuristic. LOD search is approximate and may discard the fine-scale
  winner or a competing interpretation. Its efficiency is an empirical question;
  it does not guarantee a smaller search for every input.
- Configuration is parsed as typed JSON with constructor and reference checks,
  not a general-purpose schema validation framework.
