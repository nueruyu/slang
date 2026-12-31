# Agreed terminology

Use these meanings in design discussions, documentation and implementation.
The Japanese terms preserve the wording agreed in discussion; English names are
used in repository prose and code. A code name does not override a domain meaning.

| Agreed term | English term | Meaning |
| --- | --- | --- |
| 概念 | Concept | One semantic representation; it does not contain alternative worldlines. |
| 既存概念の引き当て | Existing-concept lookup | Find existing knowledge or remembered concepts that may correspond to an input or operation result. |
| 新規概念の形成 | New-concept formation | Form a new concept. Vocabulary registration alone does not publish its existence or facts in every world. |
| 概念の選択 | Concept selection | Choose how something is understood within one worldline; other selections remain alternatives. |
| 関係評価 | Relation evaluation | Evaluate slot connections and operand attribute ownership, without computing semantic values. |
| 意味評価 | Meaning evaluation | Execute required semantic operations and compare meanings, including comparison with memory. |
| オペランド要件 | Operand requirements | Requirements declared by a slot for its operand, including attribute ownership. |
| 適合性 | Operand fitness | Whether the selected operand satisfies those requirements; distinct from semantic affinity. |
| 世界線 | Worldline | One compatible combination of selections and its own memory. |
| 可能性空間 | Possibility space | Retains alternative selections and their combinations without requiring eager world enumeration. |
| 重み | Weight | Relative support for a worldline; not by itself a normalized probability. |
| 一致度・具体度・寄与度 | Affinity, specificity, contribution | The separate quantities defined in the scoring model; not synonyms for operand fitness. |

Do not use “reference” as an umbrella for lookup, formation and selection.
Reference operations such as the interpretation of `it`, slot binding, and
selecting an existing remembered concept are different responsibilities.
Avoid “assignment” when it leaves unclear whether a concept is being selected
or an operand is being placed in a slot. “Evaluation” names a computation;
“possibility” names an alternative, not a second kind of meaning.

Existing names such as `ReferencePrior`, `SubjectChoices` and `bind_writes`
are implementation names, not additional domain concepts. Their naming and
responsibility alignment belongs to the pending possibility-execution refactor;
this documentation change does not rename APIs. Use the terms above when
explaining what those implementations do, and split mixed responsibilities
rather than introducing a mechanical synonym everywhere.

See [possibility evaluation](possibility-evaluation.md) for the agreed stage
boundary and equations, [scoring](scoring.md) for current numeric comparison,
and [semantic operations](semantic-operations.md) for numeric operators.
