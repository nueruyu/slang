# Development

Run `uv sync`, `uv run pytest` and `uv run ruff check .` at the repository root.
Model rules belong in the design documents; this page maps them to public code.

## Entry points

| Use | API |
| --- | --- |
| Text input | `Engine.infer(text, budget=...)` or `Engine.interact(text, budget=...)` |
| Resumable text input | `Engine.evaluate(text).run(budget, limit=...)` |
| Incremental input | `Understanding.feed(text)`, then `.finish(budget=...)` or `.evaluate()` |
| Non-text input | `observe(memory, observation, budget=...)` or `execute(memory, readings, budget=...)` |

All routes use the same evaluation lifecycle. `Evaluation.finish(budget)` returns
evaluated candidates and publishes evaluated statement worlds when the request
ends, including at budget exhaustion. `run(budget)` instead pauses for resumption;
it publishes only when exploration finishes. `close()` cancels pending work
without publishing it.
Use one memory per session. Do not mutate that memory externally while an
evaluator is paused.

`EvaluationBudget(max_steps=1000)` allows at most 1,000 resumable advances in
one call, shared by preparation and both evaluation phases. `result.steps`
reports the cumulative count. Calling `run` again supplies another budget.
Time limits can be combined with the step limit. A finalized execution's
`exhaustive` flag reports whether exploration was exhausted. A false value is
not an execution failure and does not prevent using its candidates or memory.

To give each ordinary evaluation request a default step budget in tests, run:

```sh
uv run pytest -p evals.pytest_budget --evaluation-steps=1000
```

Tests apply their ordinary assertions to the finalized results. Reaching the
budget does not fail or skip a test. Each request receives its own allowance;
explicit budgets override this default. Resumable diagnostics and direct
exhaustive helpers remain explicit. The current CI workflow is unchanged while
this experiment measures stopping cost and answer quality.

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
| `ConceptRecognition` | Weight concept interpretations and attribute-inference alternatives, including concepts without an outer slot |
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
