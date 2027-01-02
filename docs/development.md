# Development

Run `uv sync`, `uv run pytest` and `uv run ruff check .` at the repository root.
Model rules belong in the design documents; this page maps them to public code.

## Entry points

| Use | API |
| --- | --- |
| Text input | `Engine.infer(text, budget=...)` or `Engine.interact(text, budget=...)` |
| Resumable text input | `Engine.evaluate(text).run(budget, limit=...)` |
| Incremental input | `Understanding.feed(text)`, then `.finish(budget=...)` or `.evaluate()` |
| Open-input inspection | `Understanding.advance(max_steps=..., seconds=...)`, then `.snapshot()` |
| Non-text input | `observe(memory, observation, budget=...)` or `execute(memory, readings, budget=...)` |

All routes use the same evaluation lifecycle. `Inference.finish(budget)` returns
evaluated candidates and publishes evaluated statement worlds when the request
ends, including at budget exhaustion. `run(budget)` instead pauses for resumption;
it publishes only when exploration finishes. `close()` cancels pending work
without publishing it.
Use one memory per session. Do not mutate that memory externally while an
evaluator is paused.

`SearchBudget(max_steps=1000)` allows at most 1,000 resumable advances in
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
exhaustive helpers remain explicit. CI uses this request budget for pytest and
the evaluation commands. It records the test outcomes and work trace even when
assertions fail. The allowance is an execution policy, not a meaning constant.
Full-result equivalence tests explicitly resume small examples to completion;
they must not compare a capped result with an exhaustive one.

Text input uses prefix semantic feedback in the language runtime. The default
search advances the leading continuation once per observed prefix before
appending the next word. This is a scheduling slice, not a weight factor or a candidate limit.
Evaluated but unselected readings remain available at the next observation.
The parser offers their immediate continuations independently; semantic search
orders those continuations using the existing preview weights. Initial readings
and new multiword concepts remain separate lazy sources. Ordered text operands
finish before a following operand is bound; sharing a target does not allow an
earlier operand to skip intervening text. Packed alternatives delegate shared
target updates and validation to each retained formation. Unvisited alternatives
remain available through the deferred chart. Semantic
preview uses the core recognition, comparison and concept-selection rules, with
facts from the selected world. Its priority is not added to the final weight.
Shared input preparation resumes the same work across world contexts; it never
appends an already observed word again.

`feed` and `add` return explored prefix formations. Explicit `.chart`,
`.formations`, `.relations` and `.interpretations` inspection can request a
complete search. Use `.snapshot()` for already evaluated prefix meanings.

## Core input

```python
from slang_core import observe, new_memory
from slang_core.inference import Observation
from slang_core.models.relational import BoundOperation
from slang_core.models.possibility import Interpretation
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.semantic import Concept

concepts = {
    name: Concept(name, attributes={"location": frozenset()})
    for name in ("cup", "kitchen", "garden")
}
concepts["location"] = Concept("location")
memory = new_memory(ConceptHeap(concepts))
observation = Observation(
    (
        Interpretation.of(BoundOperation("input", "cup", "location", "kitchen")),
        Interpretation.of(BoundOperation("input", "cup", "location", "garden")),
    ),
    id="sample-1",
)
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
| `SemanticPreview` | Compute provisional meaning weights from the existing rules without publishing memory |
| `SearchSchedule` | Schedule resumable work within budgets |
| `Inference` | Coordinate input, continuation and result retrieval |

The root `slang_core` API composes storage and search implementations. Inner
layers expose their own models and contracts without importing defaults.
Comparison and parent-search caches wrap named query objects, not caller-supplied
calculation callbacks. Cached and direct queries use the same model rules.

## Formation connections

`Formation.bind(index, child, *, shapes=None)` fills an empty slot.
`replace_argument(index, child, *, shapes=None)` updates a bound operand and its
shared uses; `bind_path(path, child, *, shapes=None)` completes a nested slot
through those same operations. Rejected changes return `None` and leave the
original immutable formation unchanged.

`is_valid(*, shapes=None)` validates existing connections. `complete` separately
checks whether required operands are present. Supply the shape catalog when
matching inherited shapes of pending results. Language parsers choose positions
and traversal order; they use these model operations for all connections.
The model's `accepted_shapes(shapes=..., share_target=...)` supplies the names
used by both acceptance checks and connection indexes. Indexes distinguish
ordinary and shared-target connections; they must not exclude a connection
accepted by the model. Packing alternatives substitutes selections into existing
connections; it does not establish new connections.

## Source layout

| Directory | Responsibility |
| --- | --- |
| `core/src/slang_core/models/semantic/` | Concepts, compositions, attributes, vectors, operations and comparison |
| `core/src/slang_core/models/relational/` | Shapes, slots, operations, formations and operand requirements |
| `core/src/slang_core/models/possibility/` | Interpretations, worldlines and weight equations |
| `core/src/slang_core/models/memory/` | Branch-local memory and its knowledge-access contract |
| `core/src/slang_core/models/common/` | Shared expressions and numerical rules |
| `core/src/slang_core/inference/` | Input/result records, recognition, relation and meaning evaluation, world continuation, publication and selection |
| `core/src/slang_core/inference/ports/` | Concept/memory access, input streams, possibility search, contextual evidence and execution contracts |
| `core/src/slang_core/implementations/` | Storage, search, execution, numerical representations and data loading |
| `core/src/slang_core/_composition.py` | Default implementation wiring |
| `language/src/slang_language/models/` | Lexicon and grammar definitions |
| `language/src/slang_language/implementations/parsing/` | Tokenization, charts, indexes and prefix search |
| `language/src/slang_language/implementations/loading/` | Dataset and external vocabulary loading |
| `language/src/slang_language/implementations/learning/` | Example-based context statistics |
| `language/src/slang_language/` | Engine, input adaptation, incremental understanding and rendering |
| `tests/unit/core/{models,inference,implementations}/` | Tests for the corresponding core owner |
| `tests/unit/language/`, `tests/unit/evaluation/` | Language and evaluation-tool unit tests |
| `tests/integration/`, `tests/research/` | Cross-boundary behavior and research validation |

Package paths in this table are relative to `packages/`. Model modules own
mathematical rules; inference supplies operands and controls when they run.
Implementations change representation and work order, not the equations.
`MemoryStore` is defined with the memory model and exposed through inference
ports. This preserves inward dependencies; models never import inference ports.
Additional helper modules retain narrow responsibilities rather than merging
unrelated algorithms to achieve a particular file count.

`FormationMeanings` owns the common relation-context construction and meaning
application used by both selected-formation and chart exploration paths.
The language adapter supplies formations and applies linguistic mood. A world
returns continuation values to its input coordinator; it does not hold that
coordinator or retract a sibling result. Publication and answer selection are
separate operations in the shared inference flow.

Semantic evaluation owns its retained result streams. Updating vocabulary
projections applies to new operations; it does not restart already requested
operations. Callers do not transplant private caches. The text source owns
preparation and access to recognition candidates; search and execution request
candidates through that boundary.

## Results and lifetime

`InferenceResult` separates relation completion, semantic completion and weight
completeness. Its candidates are evaluated results, not certified global top-k.
`limit` controls returned results only. `execution` becomes available after
completion. Partial snapshots remain inspectable after cancellation.

`Memory.branches` and snapshot helpers can materialize all retained worlds for
diagnostics. Prefer lazy evaluation for inference. Temporary concept addresses
are reclaimed after their scope; published references keep needed values alive.
A session's extended vocabulary and memory must travel together when creating
another language engine.

## Performance checks

Keep handwritten benchmark inputs in `apps/evaluation/cases/`. Save generated
results, traces, profiles and test reports under the ignored `reports/` directory
or as CI artifacts. Do not commit generated dumps. Keep concise conclusions with
the revision and command; superseded raw results remain available in Git history.

```sh
mkdir -p reports
PYTHONHASHSEED=0 uv run python -m evals.trace_feedback apps/evaluation/cases/prefixes.json --seconds .2 > reports/prefixes.jsonl
PYTHONHASHSEED=0 uv run python -m evals.bench_steps apps/evaluation/cases/steps.json --max-steps 1000 --report reports/steps.json > reports/steps.jsonl
uv run python -m evals.bench_continuation --facts apps/evaluation/cases/weight-facts.json --methods baseline feedback --expected-modifier light_weight_property --trials 3 --seconds 3 > reports/weight-latency.jsonl
uv run python -m evals.bench_continuation --facts apps/evaluation/cases/brightness-facts.json --methods baseline feedback --expected-modifier light_brightness_property --trials 3 --seconds 3 > reports/brightness-latency.jsonl
```

The prefix cases contain provisional expectations, not model rules. Step-budget
checks report answer quality at stopping points. Latency checks require the
intended interpretation to contribute a leading answer. Compare the same inputs,
initial facts, targets and budgets across revisions; a timeout is a censored
measurement, not evidence that all candidates were explored.

The complete-chart and continuation traversals remain comparison tools and small
exhaustive test oracles. They are not alternative production paths. Execution
profiling and full-interpretation growth benchmarks measure separate costs
and are retained for diagnosis; do not interpret their exhaustive
completion times as leading-answer latency.

Within a fixed world, unchanged definitions must not trigger reconstruction of
its inheritance view on each operand lookup. Extending definitions invalidates
that view. Replay caches retain results, not already consumed work notifications.
Input evidence reevaluation is retained across interpretations of the same input;
parent queries refresh when their definition inputs change. These are reuse rules,
not changes to meanings, world isolation or weighting.
