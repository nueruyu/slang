# Architecture

## Dependencies

- `packages/core` owns semantic concepts, relational shapes, possible interpretations,
  branch-local memory, scoring and inference. No tokenizer or text grammar is required.
- `packages/language` maps text to formations and renders answers. It owns token
  order, ellipsis, grammatical categories and the text chart.
- `apps/cli` drives an interactive session. `apps/evaluation` owns evaluation
  commands and benchmarks. Neither package imports an app.

## Observations

An adapter may construct effects directly. Given a memory initialized with
the referenced concepts, a non-text caller can supply two possible readings.

```python
from slang_core.inference import Effect, Interpretation, Observation, observe

def locate(memory):
    return observe(memory, Observation((
        Interpretation.of(Effect("assign", "cup", "location", "kitchen")),
        Interpretation.of(Effect("assign", "cup", "location", "garden")),
    ), id="sample-1"))
```

Create one memory with `new_memory(ConceptHeap(concepts))` from
`slang_core.memory`. Each interpretation reads the same preceding context.
Multiple effects in one interpretation occur together. Separate interpretations
compete, including ones that differ before any write. A branch may share common
facts with siblings. Its dependent updates project the connected alternatives
together so a read cannot combine incompatible facts. No timeline is recorded.

## Execution strategies

`VectorComparison` specifies the affinity calculation. `SparseComparison` is
the direct implementation. `AdaptiveComparison` can switch to a local matrix.
`BranchStorage` specifies the memory operations and `new_memory` supplies
`BranchIndex` and an indexed resolver. For a reference run, construct
`Memory(heap, BranchList())` to scan branches and evaluate consensus directly.
The text adapter applies question mode before execution. A source key may
be any hashable observation identifier, including a coordinate tuple.
In the language chart, `CandidateSearch` allows either a scan
or a shape index. Indexing, batched calculations, caches and chart packing live
in the corresponding private `_optimization` modules. A faster implementation
must preserve the alternatives and their total mass, including unresolved reads.

See [slots and operations](concept-slots.md) and [semantic model](semantic-model.md).

## Workspace

Run uv commands at the repository root. The workspace installs slang-core,
slang-language, slang-cli and slang-evaluation. Core has no dependency on
the vocabulary, tokenizer, text chart, CLI or evaluation harness. The
language package assembles those core operations for text. Both apps
consume package APIs. The evaluation module remains named evals.

The spatial world separates core/concepts, language/en and
evaluation/{inference,generation,legacy}. The single-file minimal example is a portable
fixture. The starting reference on 8eaaa05 was 47 of 103 frozen spatial
turns, 12 of 12 minimal turns, 343 tests passing and two strict xfails.
