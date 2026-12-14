# Proposed semantic model

Status: exploratory design. The representation, scoring function, and search strategy below are hypotheses, not a finalized architecture.

## Computation over memory

Model interaction as a stateful computation:

```text
(output, next_memory) = infer(input, memory)
```

Memory encompasses lexical knowledge, semantic dimensions, conceptual relations, composition preferences, world knowledge, and observations. The general inference engine operates on this information instead of containing word-specific behavior.

The initial semantic model is authored manually. Learning and automatic restructuring of memory are later research questions.

## Semantic space

A concept is represented by a sparse set of coordinates on explicitly named semantic axes. Each axis specifies what its values mean, the valid range, and how comparisons should be made. An absent coordinate means unavailable information, not necessarily zero.

An illustrative fragment:

| Axis | ball | move | a |
| --- | ---: | ---: | ---: |
| nominal usage | 0.99 | 0.05 | 1.00 |
| verbal usage | 0.01 | 0.95 | 0.00 |
| physical object | 1.00 | — | — |
| movable | 1.00 | — | — |
| location | — | — | 1.00 |
| spatial change | — | 1.00 | — |

These values are examples, not measured or learned probabilities. An axis may represent a degree, a categorical distinction, or a probability if its definition warrants that interpretation. Lexical ambiguity is represented by multiple candidate senses or interpretations, each with its own coordinates and evidence.

For a set of comparable numeric axes, a possible distance is:

```text
d(a, b | context) = sqrt(sum(w[i] * (a[i] - b[i])^2))
```

The context determines which axes are relevant and their non-negative weights. The distance is a feature used in inference, not a probability by itself. Treatment of missing coordinates and normalization must be explicit so that missing information is not rewarded as similarity.

## Multiple perspectives and semantic LOD

A concept can belong to multiple abstractions, and there need not be a single global hierarchy or depth. For instance, a human can be understood as an organism, a physical entity, or an actor performing work. Membership in a task role may depend on the situation; it is not the same relation as biological classification.

Abstraction structures may be indexed by axis, group of axes, or typed relation. Categories can overlap and a concept can have multiple parents. Distinguish similarity, category membership, and directed relations such as subtype, instance, or contextual role. Proximity alone does not establish any of those relations.

A semantic LOD describes which distinctions are retained in an interpretation. Refinement adds distinctions, constraints, or bindings that were omitted at a coarser level. It does not necessarily add more tokens or increase the precision of every coordinate.

### Example

Assume word boundaries are already available:

```text
ball move from a to b
```

Possible abstractions are:

| Semantic LOD | Word/category candidates | Composed meaning |
| --- | --- | --- |
| Coarse | entity, change, relation, entity, relation, entity | change involving entities |
| Intermediate | object, spatial change, origin, location, destination, location | movement of an object between locations |
| Fine | ball, move, from, a, to, b | move(object=ball, origin=a, destination=b) |

This is an illustration of semantic refinement, not a prescribed global three-level taxonomy. Multiple candidates can survive at each level. Different words or roles can be refined to different depths.

The coarse sentence representation is composed from abstract meanings of word candidates. It is not an embedding of the raw sentence that must be computed before finding its words.

The first executable LOD experiment uses projected vectors, quantized groups and a bounded frontier of group combinations. Grouping is a search operation, not the creation of permanent concept identities. See [semantic LOD search](lod-search.md).

## Three resolutions

Semantic resolution controls which named axes and distinctions are retained.
Temporal resolution controls the contiguous extent of a representation in the
input or observation sequence; it does not mean the semantic attribute of time.
Possibility resolution controls the granularity of candidate groups, without
conflating different senses or discarding their identities on grouping.
The three operations are related but independently meaningful: projection,
ordered composition, and clustering. A dynamic temporal hierarchy can emerge
from similarities of adjacent projected representations, rather than a fixed
sentence partition. See [multiscale inference](multiscale-inference.md) for the
current executable approximation.

## Composition

Composition must preserve the roles and relationships that determine meaning. Simple vector addition or averaging would lose the distinction between:

```text
ball move from a to b
ball move from b to a
```

The initial working representation is a structured semantic expression whose concepts, roles, and relations can themselves carry semantic coordinates. The exact representation remains open.

Composition rules and preferences should be model data, expressed using generic operations. For example, a movement concept can specify that its origin and destination roles accept locations. The engine should not contain a conditional that implements the meaning of the literal word "move".

At a coarse level, composition can evaluate whether an object, a spatial change, and two location roles are compatible. At a finer level, it can bind the particular object and locations. The same coarse evaluation can be reused for different objects if all information needed by that evaluation is shared.

## Background memory

Interpretation is conditioned on memory as well as the observed words. Memory includes both general knowledge and individual, potentially uncertain observations.

Representations of memory may also have multiple levels of abstraction. A coarse representation can help select relevant knowledge; detailed facts or events provide evidence for a particular interpretation. A single aggregate vector must not replace access to the underlying memories.

For example, previous observations of the ball at location a can help interpret an ambiguous reference to a movement from a. They do not prove that the ball cannot move from another location: the world may have changed without being observed.

Keep language plausibility distinct from belief about the world. A surprising but well-formed statement can supply new evidence rather than being silently rewritten to match prior beliefs.

## Probabilistic inference

Given input x, memory M, and an interpretation s, the conceptual target is:

```text
s* = argmax_s P(s | x, M)
```

An initial implementation may use an explicit log-linear score:

```text
score(s) = sum(weight[k] * feature[k](s, x, M))
```

Features may measure surface-form compatibility, lexical senses, category and role compatibility, word order, hierarchical consistency, and relevant memory. Features and weights must be inspectable and editable. Raw scores are not calibrated probabilities; normalizing over a restricted candidate set does not by itself establish calibrated confidence.

Coarse scores guide search. If coarse and fine features are derived from the same evidence, avoid counting that evidence twice in the final objective.

### Search strategy

1. Obtain candidate words from the input. Begin with known token boundaries; uncertain segmentation is a later extension.
2. Retrieve possible lexical senses and their abstract categories from memory.
3. Compose and score candidate sentence meanings at a coarse semantic LOD, using relevant background memory.
4. Selectively refine promising candidates, retrieve more detailed memory, and update their scores.
5. Reconsider coarse interpretations when detailed evidence makes them implausible.
6. Return the best supported interpretation, alternatives, or an explicit unknown result.

Begin with exhaustive search as the reference implementation. A hierarchical implementation may use a bounded frontier, cached evaluations, or branch-and-bound if valid upper bounds on the fine scores can be established. Approximate pruning may lose the best interpretation; this must be measured rather than assumed away.

## Inference and generation

Semantic interpretation alone does not answer a question. The system also needs to evaluate a structured expression against memory and, for statements, update memory according to the meaning of the observation.

A generic state transition or inference rule can be stored in the semantic model and applied through reusable matching, variable binding, substitution, and relation operations. Start with explicit rules; automatic rule acquisition is out of scope for the first experiment.

For generation, search for a word sequence whose interpretation is compatible with the intended meaning. A canonical output format is sufficient initially. Reusing the scoring and search machinery for more general generation is a hypothesis to test, not an assumption of exact reversibility.

## Inspectability

An inference trace should identify the semantic model version, candidate interpretations, active axes and feature contributions, relevant memories, selected abstraction levels, refinement and pruning decisions, and any memory updates or inferred result.

Editing a coordinate, relation, or fact should be possible independently of the general engine. The resulting changes in the trace and output should be observable and reproducible.

## Open questions

- Which axes and composition operators are sufficient, and which require richer structured representations?
- How should a model represent and learn multiple compatible abstractions without a proliferation of hand-authored categories?
- How should coarse scores relate to fine scores so that pruning is both effective and reliable?
- Can the system choose relevant axes and memory regions cheaply enough for hierarchical search to pay off?
- How can it distinguish an unlikely interpretation from a valid but novel observation?
- How can memory, rules, and semantic axes eventually be acquired and revised from experience?

See [Research direction](research-direction.md) and [Initial experiment](initial-experiment.md).
