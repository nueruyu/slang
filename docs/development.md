# Development

Run `uv sync`, `uv run pytest` and `uv run ruff check .` at the repository root.
Model rules belong in the design documents; this page maps them to public code.

## Entry points

| Use | API |
| --- | --- |
| Complete text input | `Engine.infer(text)` |
| Budgeted text input | `Engine.evaluate(text).run(budget, limit=...)` |
| Incremental input | `Engine.begin().feed(...).evaluate()` or `.finish()` |
| Non-text input | `observe(memory, observation)` |

All routes use the same evaluation lifecycle. A budgeted evaluator can be resumed;
`close()` abandons unfinished work. Partial results do not publish memory.
Use one memory per session. Do not mutate that memory externally while an
evaluator is paused.

## Core input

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

An observation ID is optional and identifies a repeated observation. Omit it for
independent inputs. Source occurrence keys may be any hashable coordinates;
they do not require text positions.

## Execution boundaries

| Contract | Responsibility |
| --- | --- |
| `ObservationSource` | Retain input and bind it to one world's ownership context |
| `PossibilityStore` | Expose retained alternatives and their dependencies |
| `PossibilitySearch` | Select combinations and yield evaluated relation factors |
| `RelationEvaluator` | Compute operand requirements and fitness |
| `SemanticEvaluator` | Compute meaning for selected operations and operands |
| `EvaluationSchedule` | Schedule resumable work within budgets |
| `Evaluation` | Coordinate input, continuation and result retrieval |

The public inference facade supplies default implementations from private
`_optimization` modules. Core rules do not depend on those implementations.
`Memory` supplies direct comparison; `new_memory` also caches equivalent
comparisons. Keep both consistent with specification-derived examples.

## Results and lifetime

`EvaluationResult` separates relation completion, semantic completion and weight
completeness. Its candidates are evaluated results, not certified global top-k.
`limit` controls returned results only. `execution` becomes available after
completion. Partial snapshots remain inspectable after cancellation.

`Memory.branches` and snapshot helpers can materialize all retained worlds for
diagnostics. Prefer lazy evaluation for inference. Temporary concept addresses
are reclaimed after their scope; published references keep needed values alive.
A session's extended vocabulary and memory must travel together when creating
another language engine.
