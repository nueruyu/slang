# Architecture

The engine follows one path for both example worlds. A vocabulary used
for standalone semantic analysis can still be loaded with `load_vocabulary`.

1. The language package tokenizes the turn and returns all lexical senses.
2. The slot chart assembles contiguous phrases using grammatical shapes.
3. Inference folds expressions into construction values. Only statements
   supply updates. Semantic comparison and scoring evaluate the relevant
   axes separately. Operator tokens stay in the diagnostic tree.
4. Execution reads the current state or evaluates independent patches
   against the same snapshot. Memory publishes shared changes and keeps
   unresolved alternatives grouped by turn.
5. The engine renders the agreed set of references through the lexicon.
   Rendering never mutates knowledge.

[Slots and operations](concept-slots.md) describes the rules and examples.
[Semantic model](semantic-model.md) covers labels, attributes and numerical projections.

## Dependencies

- `semantic` owns meanings, shape and operation definitions, projections,
  vector comparisons and specificity. Numerical kernels stay separate
  from the rules they implement.
- `language` maps surface forms and senses. `learning` runs the independent
  vocabulary context experiment.
- `scoring` combines sense priors and contextual evidence in log space without filtering alternatives.
- `memory` owns static knowledge, the dialogue heap and pending patches.
  It does not retain a token stream.
- `inference` owns composition, interpretation and execution. `Engine`
  connects them to language and memory.

## Migration

Operation definitions now declare a result kind and either a direct action,
a role binding or a predicate slot. Migrate old `kind` and `property_update`
entries to the schema in [slots and operations](concept-slots.md). Existing
vocabulary vectors can still be loaded. Remove `requires` and
`requires_source` from operations. Both are rejected at load time.
Move direct expression attributes and values to the source concept.
Use `Interpretation.viable` for conflicts and `comparisons` for semantic
evidence. The requirement trace and operation score have been removed.

The observation predictor, control symbols and standalone alignment
definitions have been removed. The former policy, prediction traces and
CLI tuning flags are no longer available. Use `TurnResult.execution` for
diagnostics. Store shape references under `bindings`. The directory manifest
contains `unknown_response` and optional `question_marks`. Retire legacy projection, alignment and
axis fragments before loading. See [evaluation](evaluation.md) for commands.

## Workspace

Run uv commands at the repository root. The workspace installs slang-core,
slang-language, slang-cli and slang-evaluation. Core has no dependency on
the vocabulary, tokenizer, text chart, CLI or evaluation harness. The
language package assembles those core operations for text. Both apps
consume package APIs. The evaluation module remains named evals.

The spatial world separates core/concepts, language/en and
evaluation/language/en. The single-file minimal example is a portable
fixture. The starting reference on 8eaaa05 was 47 of 103 frozen spatial
turns, 12 of 12 minimal turns, 343 tests passing and two strict xfails.
