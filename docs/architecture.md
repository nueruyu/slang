# Architecture

The engine predicts a sequence of output concepts from the current context and
editable background observations. No sentence-length filter, ordered composition
schema, predicate/role binding, fact assignment/query operation, or canonical
sentence generator remains. The old exhaustive and semantic-only LOD strategies
were removed rather than maintained as parallel inference implementations.

## Boundaries

- `slang.semantics`: sparse named axes and concept vectors, projection,
  local NumPy coordinate systems, ordered composition projections and distances.
- `slang.language`: tokenization, lexical sense candidates, priors and surface
  realization of individual concepts.
- `slang.memory`: ordered input/output context and observed dialogue data.
  Dialogue boundary concepts mark input, output and completion; they are
  protocol signals, not categories of world facts.
- `slang.inference`: sparse continuation index, temporal hierarchy, possibility
  grouping, variable-length context alignment and coarse-to-fine ranking.
- `Knowledge` and `load_knowledge`: load and validate the model and observed
  sequences. The directory layout is independent of the semantic graph.
- `Engine`: append input candidates, predict one concept at a time, realize
  selected concepts, record actual output and terminate or abstain.
- `slang.cli`: interaction and inspection of actual candidate scores.

## Computation

A concept and an axis both have a sparse, explicitly named semantic vector.
Missing values and known zeros differ. Axis associations form a DAG; projection
retains terminal axes. There is no mandatory subject, object, role or world
identity representation. Different concept labels can share a vector, in which
case semantic similarity alone cannot distinguish them.

The predictor projects each concept at the configured semantic resolutions and
indexes background output transitions through sparse axis postings. Each
transition associates an observed prefix with its next concept. Prefixes may
include several turns. At runtime it retrieves a bounded subset, constructs
local coordinates, and ranks the references using the three LODs. Unambiguous
reference summaries are computed on demand and cached sparsely; input
possibilities are reconstructed at finer resolutions. Context alignment is
independent of the length and lexical categories of a sentence. Detailed
scores are linked back to retained coarse groups for inspection.

The resulting score of a possible next concept is the best fine similarity of
a retained reference that supports it. It is not a calibrated probability.
The same predictor is called again after appending the selected concept.
No valid candidate, ambiguity, unknown input or the generation limit can cause
an explicit abstention. The engine does not write predicted content into the
background index.

See [multiscale inference](multiscale-inference.md) for the numerical model,
and [evaluation](evaluation.md) for the data and diagnostics.
