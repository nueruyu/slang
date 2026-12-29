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
    Interpretation.of(Effect("input", "cup", "location", "kitchen")),
    Interpretation.of(Effect("input", "cup", "location", "garden")),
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
| Reference comparison | `Memory(heap)` evaluates each request | `new_memory(heap)` caches comparisons by reachable inputs within a turn |
| `CandidateSearch` in language | Scan the chart | Look up compatible shapes in an index |

Keep indexing, batching, caching and chart packing in private
`_optimization` modules. Compare each strategy against small reference
cases. Preserve compatible alternatives, their [weights](scoring.md)
and unanswered mass, even when the rendered output stays the same.

## Storage and lifetime

Before the first fork, the heap holds the common facts. After the fork,
each entry in `Memory.branches` contains one path's overrides and support.
Every child copies its parent's overrides and applies its own edits. Equal
entries retain their multiplicity. The CLI trace lists one entry per path.
`Memory.snapshots(keys)` preserves that order and multiplicity, and
`weighted_snapshots(keys)` pairs each projection with its support.

`Memory.worlds()` enumerates the paths for answers and verification.
The number of stored paths can grow exponentially with repeated ambiguity.
No automatic pruning is applied.

Temporary addresses expire at scope exit. Publication traces dynamic
references from static roots, published compound subjects and pending
branches, including cycles. Vocabulary indexes and abstraction caches
belong to the vocabulary and can outlive a session.

## Computing meaning

`Concept` resolves inherited attributes. `TurnProjections` materializes a
pending composition with a private turn-local ID. Comparing it allocates no
memory address and publishes no facts. See [named and formed concepts](conceptual-model.md#named-and-formed-concepts).

| Task | Entry point | Behavior |
| --- | --- | --- |
| Project to a chosen depth | `space.project_concept` | Average incoming contributions by link weight at each step. Retain terminal axes. |
| Resolve inherited IDs | `concept.identities` | Multiply activation along a path and retain the strongest occurrence of each ID. |
| Evaluate a slot expression | `evaluate` | Apply the four coordinate operations and yield each alternative independently. |
| Compare meanings | `match_terms` | Compare requested attributes and separate affinity from specificity. |

The [operation equations](semantic-operations.md) define numeric results and
branching. Field storage preserves signed coefficients; unit addresses are
only a compact encoding. Reading positive answer candidates is separate
from resolving the complete signed field for computation and comparison.

### Relative resolution along a path

`space.relative_scale(child, parent, ancestor)` multiplies fractions along
the specified links. Each parent supplies its own child scale. A concept can have different resolutions through
different parents. See [scale declarations](dataset.md#relative-scales)
and [how scales affect comparison](scoring.md#information-weighted-overlap).
