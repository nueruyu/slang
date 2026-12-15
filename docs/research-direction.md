# Research direction

## Objective

slang is a research project exploring whether an AI system can reproduce useful language understanding, reasoning, and generation through an explicit, human-understandable and editable computational model.

The long-term ambition is to approach the capabilities of general-purpose large language models (LLMs), starting with deliberately small artificial languages and worlds. This is a research goal, not a claim that equivalent general intelligence is achievable.

The primary requirement is transparency and editability: a person should be able to inspect what the system knows, how concepts are represented, why an interpretation was selected, and how changing a specific part of its knowledge affects behavior. Low CPU inference cost and memory usage are additional goals, not substitutes for correctness.

## Motivation

LLMs learn a distributed numerical approximation of linguistic and world regularities from data. They already exploit regularities and compositionality; they do not simply store every possible input-output pair. Nevertheless, their internal representations are generally difficult to inspect and edit directly.

The question is whether some of the same behavior can be obtained from explicit semantic dimensions, relationships, reusable operations, and probabilistic inference over memory. In particular, a model may avoid evaluating irrelevant information by searching a hierarchy of abstractions before considering details.

The project does not reject machine learning or probability. It investigates a different representation and organization of computation, with the initial preference for inspectable, CPU-friendly algorithms.

## Research hypotheses

These hypotheses must be tested independently.

| ID | Hypothesis |
| --- | --- |
| H1 | Named semantic axes can represent enough meaning for a small language to support context-dependent output prediction. |
| H2 | Abstract semantic and temporal context representations can support unseen combinations of known concepts without enumerating every combination in memory. |
| H3 | Multiscale search can reduce candidate evaluations and CPU time at sufficient scale while preserving useful output prediction quality. |
| H4 | Explicit temporal associations and observed context can improve predictions from ambiguous or incomplete inputs. |
| H5 | Editing the semantic model, relations, or memory can produce intended changes in behavior without changing the inference engine or retraining a dense model. |
| H6 | A common context scoring and search mechanism can produce successive output concepts without specialized parsing or world-update rules. |

Longer-term hypotheses concern learning new concepts, associations, axes and search structures from experience, and maintaining efficiency as the domain expands. The initial experiment does not attempt to validate these.

## Design principles

- **Explicit meaning:** name and document each semantic axis, its scale, and the interpretation of its values. Represent relations and uncertainty explicitly.
- **Editable knowledge:** keep vocabulary, semantic coordinates, abstraction relationships, world knowledge, and scoring parameters separate from the general engine.
- **Probabilistic interpretation:** retain competing interpretations rather than committing to a single lexical category or parse prematurely.
- **Three-space representation:** semantic properties, temporal relationships and alternative possibilities are the representation of information itself. Their LODs also permit bounded local computation. Temporal neighborhoods may group nonadjacent observations; do not give the past a privileged inference direction.
- **Context and memory:** use relevant experience and prior knowledge as evidence, without treating every departure from prior knowledge as a language error.
- **General prediction:** do not introduce a dedicated role, identity, fact-update or parsing mechanism merely to reproduce a desired answer. Test whether general semantic and temporal scoring is sufficient first.
- **Traceability:** expose actual candidate scores, evidence, refinements, and pruning decisions. An explanation should describe the computation performed rather than invent a plausible rationale afterward.
- **Local computation:** aim to evaluate only the axes, concepts, and memories required for the task. Measure the cost of finding them as well as scoring them.
- **Incremental scope:** add expressive power only when the existing experiment exposes a concrete limitation.

## Research strategy

1. Supply a small editable semantic model and abstract temporal associations, without concrete input/output examples in knowledge.
2. Estimate concepts at unobserved time positions using semantic, temporal and possibility resolution, without fixed sentence schemas or specialized world operations.
3. Evaluate unchanged gold outputs and previously unseen combinations, measuring errors and candidate survival instead of hiding failures with special rules.
4. Expand vocabulary, ambiguity, and memory size separately; measure whether the general engine remains unchanged.
5. Investigate learning from observations, including the acquisition of lexical meanings, semantic relationships, and new abstractions.
6. Compare with statistical and neural baselines on matched tasks and resource budgets as the system becomes expressive enough for meaningful comparisons.

A successful toy experiment is not evidence of general-language scalability. Negative results, including failures of abstraction or excessive knowledge-authoring cost, are valuable outcomes.

## Related work

The project combines ideas with established precedents. The following is a starting reading list, not an exhaustive survey or a claim of novelty.

- Peter Gärdenfors (2000), [Conceptual Spaces: The Geometry of Thought](https://mitpress.mit.edu/9780262572194/conceptual-spaces/): geometrical representations of concepts based on meaningful quality dimensions.
- Philip Resnik (1996), [Selectional Constraints: An Information-Theoretic Model and Its Computational Realization](https://doi.org/10.1016/S0010-0277(96)00722-6): probabilistic preferences over taxonomic concept classes and predicate-argument combinations.
- Slav Petrov (2009), [Coarse-to-Fine Natural Language Processing](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2009/EECS-2009-116.html): hierarchical refinement and efficient inference, including syntactic parsing.
- Li Dong and Mirella Lapata (2018), [Coarse-to-Fine Decoding for Neural Semantic Parsing](https://aclanthology.org/P18-1068/): generation of an abstract meaning sketch followed by refinement.
- Abhishek Panigrahi, Harsha Vardhan Simhadri, and Chiranjib Bhattacharyya (2019), [Word2Sense: Sparse Interpretable Word Embeddings](https://aclanthology.org/P19-1570/): sparse embeddings with interpretable sense dimensions.
- Abulhair Saparov and Tom M. Mitchell (2022), [Towards General Natural Language Understanding with Probabilistic Worldbuilding](https://aclanthology.org/2022.tacl-1.19/): symbolic Bayesian language understanding and reasoning with explicit world-model updates.

slang investigates how explicit axes, multi-perspective abstraction, coarse-to-fine composition, and editable background memory might work together. The effectiveness of that combination remains open.

## Further documents

- [Proposed semantic model](semantic-model.md)
- [Initial experiment](initial-experiment.md)
- [Multiscale inference](multiscale-inference.md)
