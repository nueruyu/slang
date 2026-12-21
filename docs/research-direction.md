# Research direction

## Objective

Can an explicit, editable model interpret observations, retain competing
possibilities and make useful predictions at low CPU and memory cost?
A person should be able to inspect the concepts, evidence and decisions
behind a result and change the knowledge independently of the engine.

The first experiments use small artificial languages and worlds. The
long-term language goal is to approach the capabilities of general-purpose
language models. Hierarchical search may reduce the cost of considering
irrelevant information. Learning and statistical methods remain open options.

The [core model](conceptual-model.md) separates meaning, relations and
possibilities. Time is one possible relation. A language adapter supplies
word order and grammar. Future adapters could supply spatial relationships
in images or neighborhoods in time series. These applications and general
chronological reasoning remain untested.

## Research hypotheses

These hypotheses must be tested independently.

| ID | Hypothesis |
| --- | --- |
| H1 | Named semantic axes can represent enough meaning for a small language to support context-dependent output prediction. |
| H2 | Abstract semantic and relational representations can support unseen combinations of known concepts without enumerating every combination in memory. |
| H3 | Multiscale search can reduce candidate evaluations and CPU time at sufficient scale while preserving useful output prediction quality. |
| H4 | Explicit temporal associations and observed context can improve predictions from ambiguous or incomplete inputs. |
| H5 | Editing the semantic model, relations, or memory can produce intended changes in behavior without changing the inference engine or retraining a dense model. |
| H6 | A common context scoring and search mechanism can produce successive output concepts without specialized parsing or world-update rules. |

Longer-term hypotheses concern learning new concepts, associations, axes and search structures from experience, and maintaining efficiency as the domain expands. The initial experiment does not attempt to validate these.

## Experiments and open questions

- **Meaning (H1, H2).** Measure agreement, coverage and relative resolution
  separately, including missing evidence and unequal hierarchy depths in
  both directions. Test overlapping paths against an equivalent longer
  path. A shared observation must count once and incompatible senses
  must stay separate. Path normalization and search budgets remain open.
- **Search (H3).** Increase vocabulary, ambiguity and memory size
  independently. Track candidate survival from retrieval to ranking,
  including the cost of finding relevant observations. Compare exact
  retrieval with coarse selection on the same inputs.
- **Context (H4).** Compare ambiguous inputs with and without explicit
  context. Test distant and nonadjacent observations. Measure the effect
  of ordering separately. For each axis and level, report mean and
  variance over defined values alongside their share of candidate mass.
  Low variance with little coverage provides weak evidence.
- **Editability (H5).** Change one property or relation at a time. Compare
  fixed targets before tuning weights. Keep example dialogues out of
  knowledge and preserve failures in the [evaluation](evaluation.md).
- **Generation (H6).** Test prediction at missing positions and successive
  output selection without hand-written answer rules. Measure meaning
  and wording separately.

Longer-term work includes learning lexical meanings and reusable relations
from observations and comparing statistical and neural baselines under
matched resource budgets. Small-world success cannot establish scalability.
Report negative results and knowledge-authoring costs.

## Related work

The project combines ideas with established precedents. The following is a starting reading list, not an exhaustive survey or a claim of novelty.

- Peter Gärdenfors (2000), [Conceptual Spaces: The Geometry of Thought](https://mitpress.mit.edu/9780262572194/conceptual-spaces/): geometrical representations of concepts based on meaningful quality dimensions.
- Philip Resnik (1996), [Selectional Constraints: An Information-Theoretic Model and Its Computational Realization](https://doi.org/10.1016/S0010-0277(96)00722-6): probabilistic preferences over taxonomic concept classes and predicate-argument combinations.
- Slav Petrov (2009), [Coarse-to-Fine Natural Language Processing](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2009/EECS-2009-116.html): hierarchical refinement and efficient inference, including syntactic parsing.
- Li Dong and Mirella Lapata (2018), [Coarse-to-Fine Decoding for Neural Semantic Parsing](https://aclanthology.org/P18-1068/): generation of an abstract meaning sketch followed by refinement.
- Abhishek Panigrahi, Harsha Vardhan Simhadri, and Chiranjib Bhattacharyya (2019), [Word2Sense: Sparse Interpretable Word Embeddings](https://aclanthology.org/P19-1570/): sparse embeddings with interpretable sense dimensions.
- Abulhair Saparov and Tom M. Mitchell (2022), [Towards General Natural Language Understanding with Probabilistic Worldbuilding](https://aclanthology.org/2022.tacl-1.19/): symbolic Bayesian language understanding and reasoning with explicit world-model updates.
