# Authoring a dataset

The [spatial world](../datasets/spatial-world) separates reusable meanings
and operations from their English realization. The loader combines the
following definitions. Evaluation targets stay outside inference.

| Path relative to the dataset | Contents |
| --- | --- |
| `core/concepts/` | Concept IDs, labels and attributes |
| `core/shapes.json` | Named structures with local slots, operations and comparison weights |
| `language/en/shapes.json` | English connection constraints and result shapes |
| `language/en/lexicon.json` and `language/en/lexicon/` | Surface forms and alternative readings |
| `language/en/settings.json` | Language adapter settings |
| `evaluation/` | [Inference, generation and frozen cases](evaluation.md) |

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

## Example — cup at kitchen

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

## One meaning, several grammatical uses

```json
{
  "red": [
    {"concept": "red", "shape": "adjective", "structure": "modify"},
    {"concept": "red", "shape": "noun"}
  ]
}
```

The adjective binds a target for modification. The noun can stand alone.
Both refer to the same concept. Use distinct concept IDs for independently
selectable meanings. The example worlds need no explicit lexical priors.

In a concept definition, `labels` are direct abstraction links.
`attributes` maps concept IDs to simultaneous values, also concept IDs.
For example, `{"labels":["cup"],"attributes":{"color_value":["blue","red"]}}`
describes one two-colored cup. Only labels are followed for abstraction.
All referenced IDs must exist. A concept becomes a lexical candidate
through the lexicon. A label alone does not give it a spelling.

## Resolving a description in memory

The spatial world uses the same operand sources on both sides of a
relation. The [example](../examples/references/knowledge.json) keeps
the destination fixed to isolate ambiguity in the subject.

A structure can declare a set of `sources`. Each entry contributes
operands for the same comparison. The order has no significance.

| Source | Contribution |
| --- | --- |
| `memory` | Concepts present in this branch before the operation |
| `labels` | The definition of each input label on writes |
| `composition` | A fresh construction of the input labels on writes |

Omitting sources keeps the declared value. A memory-only slot can
forward a description or leave it unspecified. Both forms substitute
the selected concept before evaluating the enclosing operation.
The standard negative predicate uses `["not", "predicate"]` for both
its projected meaning and the polarity of its effect.

A shared occurrence binds once. Separate occurrences can choose different
operands. Modifiers contribute to comparison before they are applied. A
mismatch alone cannot eliminate a candidate. Reads create no addresses.
A missing answer in one possibility contributes unknown mass.

After *red cup at kitchen* and *red cup at garden*, one possibility
updates the same concept. Others retain both places on distinct
concepts. Substitution sees only the operands present in its branch.
No recency preference or candidate cap is applied.
