# Semantic model

Status: exploratory. Semantic, temporal and possibility space describe three
aspects of information available to the system. Their LODs also make local
computation and hierarchical search possible.

## Semantic space

Every meaning has one concept ID. A semantic axis is the role a concept
plays when its ID appears as a coordinate of a vector. Each coordinate in
[0, 1] gives the strength of that property. Missing values remain distinct
from known zeros. Several properties can hold at once.

Give each concept one coherent interpretation. Split a lexical entry when
properties belong to independently selectable readings. For example, a bank
can approve a loan as an institution, have a roof as a building, or border
a river as a landform. Assign separate concept IDs to these readings and
link the same spelling to them as alternatives in possibility space. This
keeps evidence for a roof from silently becoming evidence about an organization.

Keep properties that can hold together on the same concept. A dog can be
both a mammal and a pet. Axis count alone gives no reason to split it.
Apply the same test to imported concepts before merging by spelling or
combining property lists. Choosing which properties matter in context is
a separate scoring question. Dynamic grouping of axes remains open.

For example, the following fragment uses `mammal` both as a property of
`dog` and as a concept that can be lexicalized in its own right.

```json
{
  "concepts": {
    "animal": {"vector": {}},
    "mammal": {"vector": {"animal": 1}, "description": "Mammal"},
    "dog": {"vector": {"mammal": 1}}
  },
  "lexicon": {
    "dog": [{"concept": "dog", "prior": 1}],
    "mammal": [{"concept": "mammal", "prior": 1}]
  }
}
```

A projection of the dog's vector follows the reference to mammal and
produces the animal coordinate. The lexicon selects which concepts have
surface forms. A property does not automatically become an output candidate.
Descriptions and explicit specificity are optional metadata on the referenced
concept. Local numerical matrices still have axes, indexed by concept ID.

Projection averages known coordinates weighted by positive associations. A single
link preserves its input. Explicit zero contributes to the denominator, while
missing input contributes nothing. Terminal axes retain their
coordinates. An abstract group of observations uses the same vector
representation as a word. There is no separate identity manager, symbolic
role binding or attention-specific representation.

## Temporal space

Temporal position is the order and extent of observed information, not an
intrinsic grammatical tense. At each resolution, nearby elements in a bounded
window can be clustered by semantic affinity and temporal compatibility.
The elements do not have to be adjacent. Retain original positions and child
links when forming a more abstract element. A cluster has multiple semantic
properties simultaneously, just as a lexical concept does.

Temporal patterns are explicit information about relationships in time, not
commands. A pattern relates two or more ordered element vectors at a semantic depth,
a distance interval, a weight and optionally shared semantic axes. Project
the pattern as its semantic resolution becomes coarser. Temporal order is
represented by the association; the inference operator is not restricted to
looking backward. Distance itself is absolute. The algorithm can evaluate a
missing position with evidence before or after it.

## Possibility space

A position or cluster can have alternative vectors. At coarse resolutions
quantize nearby possibilities and retain representatives and access to finer
members. Candidate groups may be refined or pruned. Coexistence of multiple
properties in a single vector is not the same as competing alternative
vectors. Possibility scores are uncalibrated support scores, not posterior
probabilities.

## Prediction

The same general operation estimates a concept at a specified unobserved
position. A temporal pattern supplies graded compatibility with observed
neighbors. Contextual support compares recurring semantic neighborhoods
at multiple resolutions, then returns to original observations for detailed
evaluation. Concept candidates are not restricted to previously observed
continuations.

The current model uses approximate local scoring and a bounded frontier.
Generation repeatedly estimates the next position; dialogue symbols and
insufficient support can end generation. Raw observations remain available
as context, not as verified logical facts.

See [multiscale inference](multiscale-inference.md) for the numerical model.
