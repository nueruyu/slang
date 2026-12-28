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
parent IDs assigns unit activation. A mapping specifies numeric activation only.
The parent declares the scale used by its direct children.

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
Disjoint settings supply zero overlap under
the [signed comparison](scoring.md#signed-affinity).

### Classification and attributes

Ask whether a concept is a kind of its parent. A person can have an
occupation. The occupation itself does not inherit age, mobility or the
other properties of a person. In spatial-world, `teacher` is a value of
`occupation`. The English noun refers to `teacher_person`, which inherits
`person` and binds `occupation` to `teacher`. The same distinction applies
to age, shape, mobility and indoor or outdoor settings.

### Relative scales

```json
{
  "person": {"labels": [], "scale": 0.001, "attributes": {"occupation": []}},
  "alice": {"labels": ["person"], "attributes": {"occupation": ["teacher"]}},
  "occupation": {"labels": [], "scale": 0.01},
  "teacher": {"labels": ["occupation"]},
  "color": {"labels": [], "scale": 0.2},
  "red": {"labels": ["color"]},
  "size": {"labels": [], "partition": ["small", "large"]},
  "small": {"labels": ["size"]},
  "large": {"labels": ["size"]},
  "cup": {"labels": []},
  "red_cup": {"labels": ["cup"], "attributes": {"color": ["red"]}}
}
```

A parent supplies one `scale` in (0, 1] for all direct children,
including materialized compositions. Each path multiplies its parents'
fractions. Neither vocabulary growth nor the number of remembered
subjects changes an existing fraction. A parent can instead list an
explicit uniform `partition` of direct children. Only listed members
receive the reciprocal of its size. The two declarations are exclusive.

Without a declared fraction, derive the range from constraints added
to the parent. Inherited facts and the new ID add no factor. In this
example a red cup gets 0.2 relative to cup and adding large gives 0.1.
Unknown calibration, removal or an unresolved joint range can leave the
derived scale unknown. The [comparison](scoring.md) charges only the
residual information where constraints already explain part of a range.

To migrate, replace nested link objects with parent IDs. Move the shared
fraction to the parent. If old siblings disagree, review classification
and select a common fraction explicitly. The loader rejects link objects.
Numeric link values remain activations.

The bundled values are hypotheses. For example, spatial-world uses 0.5 for
broad physical categories and 0.001 for the diverse children of person
and artifact. These values are provisional and do not estimate frequencies.
The same artifact scale increases the relative importance of cup when
comparing cups of different colors.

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
