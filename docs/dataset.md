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

Try `uv run slang examples/references/knowledge.json --trace`.
The [reference fixture](../examples/references/knowledge.json) declares
resolution on a structure. It contains no per-word scoring rules.

| Structure field | Binding |
| --- | --- |
| omitted | Preserve the existing address or interned construction semantics |
| `"resolution": "open"` | Search memory by description. A statement also considers a fresh address. |
| `"resolution": "refer"` | Substitute a matching stored concept. Without an argument, consider all stored constructions. |

A forwarded result supplies the description for a determiner. The fixture
maps *it*, *that* and *this* to the same concept. A standalone reference
without a candidate cannot create a fact. The fixture uses stable place
values to isolate subject ambiguity. The core accepts references on
either end. No reference operation depends on English or on token order.

For an open subject the vocabulary label itself is not an extra individual.
Candidate addresses must have the requested labels (including inherited
labels). Reads require evidence for modifiers. Writes may supply missing
attributes on a compatible subject in just that branch. Each occurrence gets one fresh option per description
on writes. Shared uses of an occurrence bind together. Queries never
introduce an address. An eligible subject with no answer contributes unknown mass. Presence and subsequent changes stay correlated.

With `red cup at kitchen` then `red cup at garden`, one branch moves the
cup and the other introduces a second cup. Each has half the mass without
other evidence. For `red cup where?` the first branch contributes only
garden, the second splits between garden and kitchen. The resulting 0.75
and 0.25 are answer weights. The answer remains unknown. Future evidence
can change the weights without merging the addresses.

The spatial world uses open descriptions for nouns, including destinations.
The evaluation control binds them to fixed vocabulary addresses.
Open bindings can grow combinatorially. No pruning, recency bias or
preference for a familiar subject is applied.
