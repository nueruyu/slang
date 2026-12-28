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

Test each claim independently using the [research method](research-method.md).
The current experiments cover small artificial worlds. A result on one
task cannot establish the other claims.

| ID | Hypothesis |
| --- | --- |
| H1 | Named semantic axes can represent enough meaning for a small language to support context-dependent output prediction. |
| H2 | Abstract semantic and relational representations can support unseen combinations of known concepts without enumerating every combination in memory. |
| H3 | Multiscale search can reduce candidate evaluations and CPU time at sufficient scale while preserving useful output prediction quality. |
| H4 | Explicit relations and observed context can improve predictions from ambiguous or incomplete inputs. |
| H5 | Editing the semantic model, relations, or memory can produce intended changes in behavior without changing the inference engine or retraining a dense model. |
| H6 | A common context scoring and search mechanism can produce successive output concepts without specialized parsing or world-update rules. |

## Current evidence and next experiments

| Hypothesis | What can be measured now | What remains to test |
| --- | --- | --- |
| H1 | Direct semantic comparisons and answers on explicit facts | Vary one property at a time and trace its contribution across contexts. |
| H2 | Held-out combinations in the minimal world | Test deeper compositions and equivalent named forms beyond the generator. |
| H3 | Exact search, indexed execution and vocabulary growth probes | Measure candidate survival, CPU time and memory under coarse selection against exact search. |
| H4 | Alternative readings, context probes and branch-local updates | Compare identical questions with different evidence. Test ordering and elapsed time separately. |
| H5 | Editable definitions and dialogue updates | Measure intended and unrelated effects of a single data edit with the engine fixed. |
| H6 | Answer selection and lexical rendering | Evaluate successive output choices independently of reference wording. |

The [evaluation guide](evaluation.md) explains how to reproduce these
measurements. In particular, successful lexical rendering gives no evidence
of general sentence generation.

## Open design questions

- **Meaning.** How well do provisional relative scales and the assumption
  of independent refinements predict useful rankings? Compare overlapping
  paths, missing values and unequal resolution in both directions.
- **Reference.** Can the same semantic rules retrieve possible referents
  without losing compatible alternatives? Direct label lookup and exact
  memory checks still constrain the current implementation.
- **Relations.** Which observed links explain changes in ranking? A dialogue
  has an input order. General reasoning over time and non-text relations
  needs separate experiments. For context probes, compare nearby and
  distant evidence. Report mean and variance by axis and level alongside
  coverage, since low variance can reflect sparse observations.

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
