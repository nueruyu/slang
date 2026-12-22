# Architecture

Run `uv sync` at the repository root. Arrows show direct dependencies
between workspace components. Neither package imports an app.

```mermaid
flowchart TD
    subgraph apps["apps"]
        cli["cli"]
        evaluation["evaluation"]
    end
    subgraph packages["packages"]
        language["language"]
        core["core"]
    end
    cli --> language
    evaluation --> language
    evaluation --> core
    language --> core
```

| Component | Responsibility |
| --- | --- |
| [core](../packages/core) | Concepts, shapes, scoring, interpretations, execution and branch-local memory |
| [language](../packages/language) | Lexicon, token order, grammar, ellipsis, chart search, question mode and rendering |
| [cli](../apps/cli) | Interactive sessions and traces |
| [evaluation](../apps/evaluation) | The `evals` commands, benchmarks, targets and reports |

For text, `Engine` finds possible formations and uses the core to bind
their slots and compute effects. A formation links a source occurrence
to its arguments. The adapter interprets positions and applies question
mode before execution. The core can also accept interpretations directly.

## Using core without text

A non-text caller can supply two readings directly. For assignment,
both the target and the value must support the attribute. An empty set
declares the axis without giving it an initial value.

```python
from slang_core.inference import Effect, Interpretation, Observation, observe
from slang_core.memory import ConceptHeap, new_memory
from slang_core.semantic import Concept

concepts = {
    name: Concept(name, attributes={"location": frozenset()})
    for name in ("cup", "kitchen", "garden")
}
concepts["location"] = Concept("location")
memory = new_memory(ConceptHeap(concepts))
observation = Observation((
    Interpretation.of(Effect("assign", "cup", "location", "kitchen")),
    Interpretation.of(Effect("assign", "cup", "location", "garden")),
), id="sample-1")
result = observe(memory, observation)
assert result.published and result.unresolved
```

Use one memory per independent session.
An `Observation.id` is an optional nonempty string used for deduplication.
An `Occurrence.key` identifies a source within a formation and can be any
hashable value, including a coordinate tuple. See the [conceptual model](conceptual-model.md)
for the meaning of alternatives.

## Execution strategies

| Contract | Reference | Optimized |
| --- | --- | --- |
| Directional inference | `Comparison.connection` | Packed charts cache the same function with ordered operands |
| `BranchStorage` | `Memory(heap, BranchList())` scans branches | `new_memory(heap)` uses `BranchIndex` and an indexed resolver |
| `CandidateSearch` in language | Scan the chart | Look up compatible shapes in an index |

Keep indexing, batching, caching and chart packing in private
`_optimization` modules. Compare each strategy against small reference
cases. Preserve compatible alternatives, their [weights](scoring.md)
and unanswered mass, even when the rendered output stays the same.

## Storage and lifetime

A memory can represent independent choices as separate groups. A read
projects the relevant groups onto the requested attributes. Dependent edits
also follow correlations through earlier groups. Identical projected states
can share storage while retaining distinct evidence. A connected group can
still grow exponentially.

Temporary addresses expire at scope exit. Publication traces dynamic
references from static roots, published compound subjects and pending
branches, including cycles. Vocabulary indexes and abstraction caches
belong to the vocabulary and can outlive a session.

### Inheritance and meaning

Parent links describe one step of traversal. Each concept contributes its own
ID at unit strength, including concepts materialized from a composition.
Inheritance brings in those ID attributes and scoped values. A value's identity
stays under its axis, so a subject carrying a color does not become a color.
Arithmetic uses the resulting sparse coordinates. Matching selects the requested
scopes from the same identity traversal. Turn projections materialize each pending
composition as a concept with a turn-local ID. These IDs are private to the
projection and never allocate memory addresses or publish branch facts.

Use `match_terms` for semantic comparisons. The former scalar and batch
error APIs (`SemanticFit.compare`, `match_rows`, `matching_errors` and
`SemanticVector.squared_errors`) and hierarchy weights have been removed.
Matrix projection and sparse arithmetic remain available independently.

### Relative resolution along a path

`space.relative_scale(child, parent, ancestor)` multiplies the fractions
on the specified direct links. The same child can have different resolutions
through different parents. A scale belongs to an edge, independently of the
activation carried by that edge.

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

For a named or materialized child, derive the fraction from additional
constraints relative to the parent. Inherited facts and the new ID add no
factor. This first approximation assumes independence across distinct axes.
Here red contributes 0.2 and adding large gives 0.1. A missing calibration,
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
