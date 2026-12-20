# Semantic model

See [architecture](architecture.md) for dialogue state and execution.

## Semantic space

A concept has a set of labels and optional attributes. All labels,
attribute keys and attribute values are concept IDs. For example,
`{"labels":["cup"],"attributes":{"color_value":["blue","red"]}}`
describes a compound with two simultaneous colors. Following label
references supports multiple paths of abstraction. Attribute references
do not participate in this traversal.

The numerical kernels receive a sparse vector with one unit coordinate
per direct label. Legacy vocabulary files may supply a weighted `vector`
in place of `labels`. Those coordinates retain their original weights.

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
    "animal": {"labels": []},
    "mammal": {"labels": ["animal"], "description": "Mammal"},
    "dog": {"labels": ["mammal"]}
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

Projection averages coordinate values weighted by positive parent
associations. A single link preserves its input. Terminal axes persist
in fixed-depth projection. The abstraction-level sequence stops when
there are no more parent links.

## Time and alternatives

Slot direction and ordered constituent spans encode word order within a
turn. Each complete formation selects one sense per occurrence. Different
formations can produce the same changes. The state publishes changes
shared by all supported interpretations and retains correlated differences.
[Slots and operations](concept-slots.md) describes resolution and lifetime.
