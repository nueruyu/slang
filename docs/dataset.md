# Authoring a dataset

The [spatial world](../datasets/spatial-world) separates reusable meanings
and operations from their English realization. The loader combines the
following definitions. Evaluation targets stay outside inference.

| Path relative to the dataset | Contents |
| --- | --- |
| `core/concepts/` | Concept IDs, labels and attributes |
| `core/shapes.json` | Named structures with local slots, operations and comparison weights |
| `language/en/concepts/` | Optional concepts used by English, in the same format and ID space as core |
| `language/en/shapes.json` | English connection constraints and result shapes |
| `language/en/lexicon.json` and `language/en/lexicon/` | Surface forms and alternative readings |
| `language/en/settings.json` | Language adapter settings |
| `evaluation/` | [Inference, generation and frozen cases](evaluation.md) |

## Concept definitions

Each concept requires `labels`. Use an empty list for a root. A list of
parent IDs assigns unit activation. A mapping can specify numeric activation
or a relative scale.

To migrate an old `vector` mapping, rename the key to `labels` and preserve
its numeric entries as activations. The loader rejects `vector` and
absolute `specificity` fields.

The `attributes` mapping gives simultaneous values by axis. For example,
`{"labels":["cup"],"attributes":{"color_value":["blue","red"]}}` describes
one two-colored cup. All IDs must exist. A spelling comes from the lexicon.

An empty list such as `"color_value": []` declares an attribute whose value
is unknown. Inherited values still apply. Omit the key throughout the
ancestry to leave the attribute undeclared. An explicit exclusion is
evidence against a particular value.

Use `labels` for inheritance. Put associations such as typical settings in
`attributes`. In spatial-world, cup and kitchen both have
`"typical_context": ["context_household"]`. Harbor has both aquatic and
industrial settings. A slot can select `typical_context` to compare just
these values. The eight overlapping settings use a provisional scale of
0.5 each (one bit per association). They do not form a partition.
Different settings on this field can count as opposing evidence under
the [signed comparison](scoring.md#signed-affinity).

### Relative scales

```json
{
  "color": {"labels": []},
  "red": {"labels": {"color": {"scale": 0.2}}},
  "size": {"labels": [], "partition": ["small", "large"]},
  "small": {"labels": ["size"]},
  "large": {"labels": ["size"]},
  "cup": {"labels": []},
  "red_cup": {"labels": {"cup": {}}, "attributes": {"color": ["red"]}}
}
```

An explicit scale is in (0, 1]. A partition declares equally sized exclusive
alternatives. Each listed member needs a direct link without its own scale.
Numeric label entries remain activations. Vocabulary size supplies no prior.

Without an explicit scale, derive the fraction for a named or materialized
child from constraints added to the parent. Inherited facts and the new ID add no
factor. This first approximation assumes independence across distinct axes.
In this example red contributes 0.2 and adding large gives 0.1. A missing calibration,
ambiguous value path, removal or unresolved joint range returns `None`.
The [semantic comparison](scoring.md) converts calibrated ranges to
information and counts the underlying constraints once per scope.

The two bundled worlds use provisional ranges. A link of 1 denotes the
same modeled extent, 0.5 a broad subdivision, 0.2 a narrower category,
0.1 a family of values, 0.05 a specialized kind and 0.01 a very small
part of a broad domain. These are modeling assumptions, independent of
the frequency of words, vocabulary size and evaluation results. For
example, cup covers 0.05 of artifact and 0.01 of movable. Its redundant
link to physical_object records the product 0.05 × 0.2 along artifact.
Overlapping domains need not sum to one.

## From definitions to effects

```mermaid
classDiagram
    Lexicon "1" *-- "*" Entry : lists readings
    Entry --> Concept : concept
    Entry --> LanguageShape : shape
    Entry --> Structure : optional structure
    LanguageShape --> Shape : supplies constraints
    Structure --> Shape : supplies operations
    Shape "1" *-- "*" Slot
    Slot --> "0..1" Operation : effect
    Operation ..> Effect : resolved with arguments
```

The diagram shows relationships between definitions and runtime values.
`LanguageShape` and `Structure` denote JSON definitions. The loader matches
their local slot names and compiles references to slot indices. A slot's
`effect` declares an operation. Binding concrete arguments produces the
effects of an interpretation.

## Position example

The English lexicon links the spelling to a concept, a grammatical shape
and a reusable structure.

```json
{
  "at": [
    {"concept": "at", "shape": "prepositional_predicate", "structure": "position"}
  ]
}
```

The English shape finds a noun before `at` for `subject` and a noun after it
for `location`. The [core structure](../datasets/spatial-world/core/shapes.json)
uses those names without specifying word order.

```json
{
  "position": {
    "slots": {
      "subject": {
        "effect": {
          "result_kind": "statement",
          "action": "assign",
          "attribute": "location",
          "operand": "location"
        },
        "weights": {"spatial": 1}
      },
      "location": {"weights": {"spatial": 1}}
    }
  }
}
```

The owner of the operation is the default target, here `cup`.
`attribute` names the axis to update. `operand` names the slot supplying
its value, here `kitchen`. The resulting effect is
`Effect("assign", "cup", "location", "kitchen")`.
Both the subject and the assigned value must support the attribute,
directly or through inheritance. See the [runnable example](architecture.md#using-core-without-text).
Positive `weights` select [comparison axes](scoring.md) and their importance.

For movement, the `change` structure clears the subject's location. Its
optional path supplies a replacement via `role: destination` and explicitly
names `target: subject`. The assignment takes effect alongside the clear
regardless of slot order. An absent optional path contributes no assignment.
A missing required operand invalidates that reading. `compare_role: origin`
compares the origin with the location before the update.

## Values and modifiers

```json
{
  "red": [
    {"concept": "red_property", "shape": "adjective", "structure": "modify"},
    {"concept": "red", "shape": "noun"}
  ]
}
```

The noun names the value `red`, which inherits `color_value`. The adjective
uses `red_property`, defined in `language/en/concepts/modifiers.json` as
`{"labels": [], "attributes": {"color_value": ["red"]}}`. The same operation
applies those attributes in `red cup` and `cup is red`. The two definitions
have distinct IDs. Language definitions cannot override core concepts.
