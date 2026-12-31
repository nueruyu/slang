# Terminology

| Term | Meaning |
| --- | --- |
| Concept | One semantic representation, independent of alternative worldlines. |
| Existing-concept lookup | Find knowledge or remembered concepts that may correspond to an input or operation result. |
| New-concept formation | Form a concept. Registering a vocabulary entry does not publish its existence or facts in every world. |
| Concept selection | Choose an interpretation within one worldline while retaining other selections as alternatives. |
| Input | Concepts and possible connections supplied by an adapter. |
| Possibility storage | Retain alternatives and their shared selections without requiring their Cartesian product. |
| Possibility search | Select the next compatible combination for semantic evaluation using relation weights. |
| Result retrieval | Return computed results and completion status without treating unevaluated possibilities as false. |
| Relation evaluation | Evaluate slot connections and operand attribute ownership without computing semantic values. |
| Semantic evaluation | Execute semantic operations and compare meanings, including comparison with memory. |
| Operand requirements | Requirements declared for an operand, including attribute ownership. |
| Operand fitness | Whether an operand satisfies its requirements. |
| Worldline | One compatible combination of selections and its own memory. |
| Possibility space | Alternative selections, their dependencies and weights. |
| Weight | Relative support for a worldline. Normalization requires a specified set of alternatives. |
| Affinity, specificity, contribution | The distinct quantities defined by the semantic scoring model. |

See [possibility evaluation](possibility-evaluation.md), [scoring](scoring.md)
and [semantic operations](semantic-operations.md) for equations and examples.
