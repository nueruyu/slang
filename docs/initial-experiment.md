# Initial experiment

## Purpose

Test the smallest useful instance of the proposed model: an artificial language that describes the location and movement of an object, maintains observations in memory, and answers location questions.

The experiment is intentionally narrow. Its purpose is to establish an inspectable inference mechanism and a reference for later comparisons, not to demonstrate general natural language understanding.

## Minimal world and vocabulary

The world initially contains one object and two locations. The following nine lexical entries are sufficient for the first experiment.

| Word | Initial interpretation |
| --- | --- |
| ball | A movable physical object |
| a | A location |
| b | A location |
| move | A spatial change involving an object and locations |
| from | Origin role |
| to | Destination role |
| at | Current location relation |
| where | Query for a location |
| unknown | Response when a location is not established |

The first three entries denote particular entities. Punctuation and whitespace are not vocabulary entries. Words are not reserved keywords in the inference engine; their meanings are part of the editable model. Alternative concepts such as `box` and `c` will be added as data in later tests, not included in the initial vocabulary.

Input describes observations rather than requesting physical actions. Initially, all interactions are sequential, and there is no unobserved simulation state available to the engine.

### Example interaction

```text
> ball where?
unknown
> ball move to a
> ball move from a to b
> ball where?
ball at b
```

The model should compose a movement interpretation, apply its semantic effect to memory, and generate an answer from that memory. It should not recognize these strings through hard-coded sentence patterns.

## Minimal semantic model

Start with only the distinctions needed for the experiment:

- Lexical evidence for nominal, verbal, relational, and interrogative usage.
- Entity categories for physical objects and locations.
- Spatial state and spatial change.
- Roles for the affected object, origin, destination, and queried location.
- Explicit abstraction relationships and generic composition preferences.
- Observations of entity locations and a movement rule that updates the current location when the destination is known.

Represent roles explicitly so that the origin and destination cannot be confused by vector averaging. Use data-defined rules to relate an interpreted movement to the current location relation. The inference engine must not depend on the literal vocabulary.

An unknown destination remains unknown after a departure without a specified destination. Do not invent a new location from the set of known places unless a separate, explicit world constraint justifies that inference. Keep observation history distinct from current beliefs.

## Implementation sequence

### Phase 1: Reference inference

Use whitespace-delimited words with optional terminal punctuation. Given the editable lexicon, enumerate candidate senses and structured compositions, score them, and select an interpretation or report uncertainty. Apply a small set of generic memory and inference operations, and generate a canonical answer.

This phase establishes a correct reference algorithm, with no need for a complex vector database, neural network, grammar framework, or automatic learning.

### Phase 2: Semantic LOD

Using the same final scoring objective and data, introduce coarse-to-fine evaluation of abstract lexical categories and composed meanings. Retain multiple candidates where necessary, selectively refine them, and record which computations were avoided.

Do not introduce fixed sentence-span subdivision as the definition of LOD. The key experiment is refinement of the semantic distinctions attached to words, roles, composed meanings, and relevant memory.

The first LOD implementation compares projected group combinations against the exhaustive reference, including optional inter-role similarity preferences. It records coarse and fine evaluations and includes a synthetic benchmark. See [semantic LOD search](lod-search.md). The newer multiscale strategy also tests adjacent temporal composition,
possibility grouping, bidirectional score propagation, local matrix kernels,
and bounded background retrieval. See [multiscale inference](multiscale-inference.md).
The scaling benchmark reports local pair evaluations separately from complete
reference assignments. General language understanding and background truth
inference remain unverified.

### Phase 3: Robustness and extension

Introduce typo-tolerant lexical candidates, optional words or roles, and explicit contextual references. Uncertain word boundaries may be added later through candidate segmentation, but are not required for testing the initial semantic LOD hypothesis.

Add new entities, additional candidate senses, and larger memory sets through model data. Introduce other kinds of state changes only when the existing design has been evaluated.

## Validation cases

Each case starts with an empty memory unless the preceding observations are specified. Answers below describe the expected semantics; a canonical surface realization is sufficient.

| ID | Observations / input | Expected behavior |
| --- | --- | --- |
| T01 | `ball where?` | Return unknown. |
| T02 | `ball at a`; `ball where?` | Return location a. |
| T03 | `ball move to a`; `ball where?` | Return location a. |
| T04 | `ball move to a`; `ball move from a to b`; `ball where?` | Return location b. |
| T05 | T04 followed by `ball move from b to a`; `ball where?` | Return location a. |
| T06 | Interpret `ball move from a to b` and `ball move from b to a` separately. | Produce distinct origin and destination bindings. |
| T07 | `ball at a`; `ball move from a`; `ball where?` | Do not claim a known destination; preserve the partial observation. |
| T08 | `ball at a`; `ball move fron a to b`; `ball where?` | Resolve the typo using lexical similarity and semantic context; return b. |
| T09 | `ball at a`; `move to b`; `where?` | With sufficient contextual evidence, resolve the object as ball and return b; otherwise retain uncertainty. |
| T10 | `ball at a`; `ball move from b to a` | Recognize the conflict with prior memory without silently changing the input. |
| T11 | Add `box` and `c` to the model; independently move ball and box to different locations. | Track each entity correctly without changing engine code. |
| T12 | Generate a canonical answer from a known location and interpret it again. | Preserve its semantic representation. |
| T13 | Edit a lexical meaning or an observed fact, then rerun inference. | Show the expected behavior change and its cause in the trace. |
| T14 | Introduce plausible distractor senses or categories. | Use semantic and memory evidence to select the correct interpretation or abstain when ambiguous. |

T01–T06 and T12 form the initial milestone. The remaining cases are incremental experiments, not requirements to implement every feature at once.

## Evaluation

### Correctness and generalization

Measure semantic interpretation accuracy, question-answer accuracy, memory state accuracy, and inappropriate confident answers on ambiguous or incomplete inputs. Keep a set of unseen combinations of known concepts, so correct behavior cannot be attributed only to memorized sentence examples.

Compare candidate-level interpretations and final answers, not just exact output strings.

### Efficiency

Compare exhaustive and coarse-to-fine inference with identical semantic data, candidate definitions, scoring objectives, and inputs. Report:

- Number of candidate compositions and feature evaluations, including coarse evaluations.
- End-to-end CPU latency, separating initialization and warm inference where appropriate.
- Peak runtime memory and persistent model/knowledge size.
- Exact agreement with exhaustive search, plus any loss of accuracy or candidate recall caused by pruning.
- Cost of indexing, caching, and retrieving background memory.

Scale the numbers of entities, senses, semantic dimensions, and remembered observations independently. Report the hardware and configuration. A nine-word language may be too small for a speed advantage to outweigh search overhead; use it for correctness first.

### Editability and transparency

For every experiment, retain a reproducible trace showing the input, candidate meanings, active axes, score contributions, background evidence, and resulting memory operations. Verify that a targeted knowledge edit changes the intended result without a code change, and check for unintended changes to unrelated cases.

Track the size and authoring effort of semantic data, not only engine code. Moving complexity into manually maintained knowledge is not automatically an improvement.

## Initial success criteria

The first milestone is complete when:

1. The reference system can interpret the core sentences, update memory, and generate the expected answers.
2. The lexicon, axes, relations, and movement semantics are editable model data rather than word-specific branches in the inference engine.
3. The actual computations and relevant memory are inspectable.
4. The test cases can be run reproducibly on a CPU without an LLM.

The subsequent LOD milestone must demonstrate reduced search work while preserving the reference results on the evaluation set, or document precisely where and why it fails. A measurable end-to-end speedup is a separate criterion at larger scales.

## Non-goals

The initial implementation does not target natural-language coverage, autonomous learning, general-purpose reasoning, a graphical editor, distributed storage, or performance parity with modern LLMs. The exact representation format, programming language, and optimization techniques remain open.

See [Research direction](research-direction.md) and [Proposed semantic model](semantic-model.md).
