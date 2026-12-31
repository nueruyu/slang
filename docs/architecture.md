# Architecture

The [conceptual model](conceptual-model.md) defines meanings, relationships and
worldlines. The [evaluation contract](possibility-evaluation.md) defines stage
boundaries, weights and partial results.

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

## Evaluation lifecycle

All execution paths use `slang_core.inference.Evaluation`. A source implements
`ObservationSource.prepare()` and `interpretations()`. Preparation yields work
boundaries without semantic arithmetic; interpretation production yields
`PreparedInterpretation` values with completed relation weights. The evaluator
owns budgets, execution, cancellation, partial results and atomic publication.

```mermaid
flowchart TD
    Text["TextSource: tokens and grammar"] --> Source["ObservationSource"]
    Direct["ReadingSource: supplied interpretations"] --> Source
    Text --> Formation["FormationSource: generic relation choices"]
    Formation --> Source
    Source --> Run["Evaluation: one resumable lifecycle"]
    Run --> Meaning["Meaning execution"]
    Meaning --> Memory["World-local memory"]
```

| Entry point | Use of the shared lifecycle |
| --- | --- |
| `Engine.infer(text)` | Run text sources to completion. |
| `Engine.evaluate(text).run(budget)` | Run the same sources within separate relation and meaning budgets. |
| `Engine.begin().feed(...).finish()` | Retain chart spans as words arrive; execute each completed observation through the same evaluator. |
| `observe(memory, observation)` | Prepare supplied interpretations through `ReadingSource`, then run the evaluator to completion. |

`TextSource` handles words, lexical registration, text spans and question mode.
`FormationSource` handles generic relation alternatives, ownership metadata and
lazy meaning compilation. The language adapter does not choose worldlines,
normalize their weights or manage temporary addresses. `Understanding` only
manages incremental text and observation boundaries.

`Interpretation` contains meaning and operation data. `PreparedInterpretation`
is the execution-stage contract, not a new semantic concept. Execution consumes
prepared interpretations; update and answer paths never repair missing relation
evaluation. Diagnostic composition APIs can enumerate meanings without publishing
memory, using the same formation source and compiler.

`EvaluationBudget` belongs to inference execution. The generic `Work` driver is
in `common`; probability models do not depend on clocks or execution deadlines.

## Using core without text

A non-text caller can supply two readings directly. An operation can introduce
an existing attribute axis on its target. An empty set declares the axis
without giving it an initial value; absence supplies an empty operand during
field evaluation. The assigned value need not declare the target's attribute.

```python
from slang_core.inference import BoundOperation, Interpretation, Observation, observe
from slang_core.memory import ConceptHeap, new_memory
from slang_core.semantic import Concept

concepts = {
    name: Concept(name, attributes={"location": frozenset()})
    for name in ("cup", "kitchen", "garden")
}
concepts["location"] = Concept("location")
memory = new_memory(ConceptHeap(concepts))
observation = Observation((
    Interpretation.of(BoundOperation("input", "cup", "location", "kitchen")),
    Interpretation.of(BoundOperation("input", "cup", "location", "garden")),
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
| Directional inference | `Comparison.connection` | Reuse computations for identical ordered operands and world-local dependencies |
| Reference comparison | `Memory(heap)` evaluates each request | `new_memory(heap)` caches comparisons by reachable inputs within a turn |
| `CandidateSearch` in language | Scan the chart | Look up compatible shapes in an index |

Keep optional indexing, batching and vectorization in private `_optimization`
modules. `Engine` selects the chart search strategy at construction; text sources
use the supplied chart interface. Definition-view caches stay inside the memory
implementation, separate from meaning rules. Compare strategies against small
reference cases. Preserve compatible alternatives, their [weights](scoring.md)
and unanswered mass, even when the rendered output stays the same.

## Storage and lifetime

Before the first fork, the heap holds the common facts. After the fork,
each entry in `Memory.branches` contains one path's overrides and support.
Independent updates retain their choices without constructing their Cartesian
product. Selected worlds retain parent/difference records. `Memory.branches`
materializes an exhaustive diagnostic snapshot on demand. Inference still gathers
children before exact publication. Equal entries retain their multiplicity. The CLI trace lists one entry per path.
`Memory.snapshots(keys)` preserves that order and multiplicity, and
`weighted_snapshots(keys)` pairs each projection with its support.

`Memory.worlds()` enumerates the paths for answers and verification.
The number of stored paths can grow exponentially with repeated ambiguity.
No automatic pruning is applied.

`ConceptHeap` is the memory-facing facade. Internally, `ConceptDefinitions`
owns session definitions and immutable inheritance views. `ConceptAddresses`
owns address allocation, fact tables, indexes and lifetime management. The heap
resolves meanings and validates a whole update before delegating storage changes.
Neither storage component schedules inference or chooses interpretations.
Snapshots detach mutable address tables and definition registries; immutable
semantic values can be shared without sharing post-fork facts.

Temporary addresses expire at scope exit. Publication traces dynamic
references from static roots, published compound subjects and pending
branches, including cycles. Vocabulary indexes and abstraction caches
belong to the vocabulary and can outlive a session.

## Computing meaning

`Concept` and `Composition` both hold immutable `Attributes`: an axis maps to
signed numeric coordinates. `Composition` holds the evaluated values of a
formed concept, not an operation log. Materializing or comparing it never
replays arithmetic. `TurnProjections` supplies a private turn-local ID;
comparison allocates no memory address and publishes no facts.

`Concept.resolved_attributes` is the single inheritance resolver for definitions,
formed values and memory fields. Definitions override individual coordinates;
branch observations replace a whole field. Memory supplies only the updates
visible in the selected branch. A dynamic subject's initial attributes become
visible when that subject is published in that branch, not merely because its
address exists.

Before comparison, an internal view holds resolved attributes, actual ID
coefficients and inheritance metadata. Already-evaluated vectors retain their
coordinates exactly: ancestry is used for information paths, never to recreate
removed coordinates. Comparison does not build a synthetic concept and then
repair its projected coefficients. See [named and formed concepts](conceptual-model.md#named-and-formed-concepts).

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

### Operation lifecycle

`Operation` defines a slot expression. `BoundOperation` in inference identifies
its concrete target and operand; `Interpretation.operations` retains these
operations for evaluation and provenance. They are not attribute values.

Inference prepares operands, calls the shared semantic `evaluate`, then stores
each result in its own possibility. Field expressions store signed attribute
coordinates; resolved-meaning expressions store the calculated vector and its
operation provenance. Reading either value does not execute its producing
operation. When a meaning is requested, formation uses the same evaluator and stores its
result directly in `Composition.attributes`. Token addition prepares relations
and ownership only; it does not run that evaluator.

The `effect` key in the dataset and `Slot.effect` remain the declaration of an
operation. Runtime evaluation uses `BoundOperation` and numeric attributes.

### Session vocabulary

`ConceptHeap.introduce` registers empty named descriptions in a session-local
semantic space. The original vocabulary remains immutable. This registry is
address metadata; observed attributes and subject existence are still stored
in the executing branch. Existing meaning caches remain valid because this
operation never replaces a definition.

`Engine` extends its own lexical knowledge for unknown words. It takes atomic
roles from the slots of the supplied grammar, without a core dependency on
noun categories or token spelling. Preparation is shared by `compose`,
`interpret` and `infer`; both chart strategies receive the extended knowledge.
To resume the extended vocabulary with another engine, pass the current
engine's `knowledge` together with its `memory`.

### Branch-local inferred inheritance

The memory patch can hold `Parents` metadata for a session-introduced description.
This stores an ordinary inheritance choice separately from attribute values;
it is not a semantic axis. `heap.space_for(local)` supplies an immutable view
of the definitions in one world. Static definitions and lexical entries are
unchanged. Empty parent metadata represents the unmatched hypothesis.

The semantic parent selector finds broadest explanations of nonempty observed
attribute subsets. Unknown-scale alignment is centralized in semantic comparison,
including recursive reference fields; callers and caches use the same rule. Inference
uses explicit observations to propose alternatives. Each input's ordinary
comparison and reference factors score the resulting world. Field resolution,
reference comparison, arithmetic operands and connection comparison consume the
selected world's definitions. Reference-cache dependencies include the parent
metadata, so equal observed values with different inferred parents cannot share
an incorrect comparison result.

### Input evidence and reevaluation

Inference records the comparisons, selected targets, eligible candidates and
pre-input facts behind each input factor. A private evidence implementation
extends the numeric `Evidence` supplied by possibility. Its occurrence number
keeps distinct accepted inputs distinct; explicit observation IDs still provide
idempotency. The common prefix retains its evidence even before the first fork.

Parent inference only enumerates candidate patches. Input evaluation computes
one factor per input and replaces changed factors when inheritance changes.
A read-only heap view supplies the recorded prefix together with branch-local
pre-input facts. Future subjects never enter past candidate sets. No writes are
replayed. Evidence retains dynamic references only when mutable parent dependencies can
require reevaluation. Immutable comparisons keep numeric factors without pinning
obsolete values. CLI
traces expose numeric factors without serializing the internal replay inputs.

Turn-local evaluation reuse shares computation only, never facts or world
weights. Retaining comparison inputs costs memory; automatic pruning and
compaction of these records have not been implemented.

## Partial evaluation results

Relation evaluation projects attribute ownership and inferred parents from
stored memory choices. Projection shares computations only; it does not combine
worldlines or their evidence. Semantic evaluation visits selected readings and
memory worlds lazily and retains completed raw-weight outcomes. Only a complete
observation is published. Partial results carry a detached heap snapshot and
remain inspectable after cancellation. See [possibility evaluation](possibility-evaluation.md)
for budgets, conditional normalization and result limits.
