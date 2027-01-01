# Incremental understanding

The experiment asks whether inputs can be understood progressively while
retaining alternative meanings and independent memories. The
[possibility contract](possibility-evaluation.md) defines the weights; this page
describes what to test, rather than redefining those equations.

## Example progression

The [incremental ranking examples](incremental-ranking-examples.md) provide
provisional word-by-word expectations, contrasting memories and a verification
sequence. They are experiment targets, not yet a claim about current rankings.
The [incremental evaluation proposal](incremental-evaluation-proposal.md)
describes the feedback loop and how to update existing weight factors.
The [feedback experiment](feedback-search-experiment.md) records prefix checks,
matched answer latency of the earlier opt-in trial. The shared runtime and its
remaining limits are covered by [production validation](production-feedback.md).

For `red cup is light`, retain alternatives as each concept arrives:

1. `red` supplies possible meanings and pending connections.
2. `cup` permits a modified cup, while other interpretations remain available.
3. `is` permits operations on that formed concept.
4. `light` supplies operand alternatives. Their requirements determine relation
   fitness; semantic operations and comparisons with memory determine the
   resulting meanings.

A following `cup is big` can concern the same cup or another cup. Each complete
combination has its own memory. Punctuation guides the language adapter but is
not a rule that erases earlier possibilities.

## Concept recognition and context

Concept recognition retains existing interpretations, new concepts and
attribute-inference alternatives. New concepts begin without invented attributes
or parents. Connections supply contextual fitness; they do not own recognition
or its [raw factors](possibility-evaluation.md#concept-recognition). Recognition
also applies without an outer connection. Weights are not divided among competitors.

A concept formed by an inner relation is the operand of the next relation.
The outer relation evaluates its own requirements and carries the inner factors
once. Meaning evaluation uses that same selected combination.

## Verification cases

| Case | Required property |
| --- | --- |
| An unknown concept moves to a known location | Retain an attribute-inference alternative and its later reuse |
| A new description gains multiple attributes | Retain partial parent explanations and the no-parent alternative |
| Repeated modifiers followed by a question | Fitting relations must not lose weight simply because there are many of them |
| Independent binary numeric outcomes | Return an evaluated answer before enumerating their full Cartesian product |
| A statement followed by a question | Let each evaluated statement world proceed without waiting for its siblings |
| Different worlds return the same value | Preserve each world's weight and memory independently |

Use hand-calculated factors for small cases. Compare direct and optimized paths
against those values, not just against each other. Answer expectations should
state the memory and intended interpretation explicitly.

## Measuring useful latency

Use the same vocabulary, initial facts, input and expected answer for both
revisions. Include input preparation, relation search, semantic work and answer
retrieval in elapsed time. Report the first plausible leading answer, whether
it remains a leader, and any unresolved ties. An expected answer is a measurement
target only; it must not guide the search.

For the repeated-modifier probe, the memory contains a lightweight cup in the
kitchen. The question is eight occurrences of `light`, followed by `cup where?`.
Inspect the all-lightweight interpretation separately from brightness and
whole-phrase-new interpretations. Distinguish a low evaluated weight from an
interpretation that search has not reached.

Old timing and ranking measurements from different weighting formulas are not
current behavior. Record revision, parameters and commands with each new
measurement; see [evaluation](evaluation.md).

## Earlier ranking measurements

These measurements preceded the concept-recognition correction. They identify
earlier symptoms and are not current ranking claims:

- In the repeated-modifier probe, the all-lightweight interpretation has raw
  relation weight one and a kitchen-answer factor of 0.95. Explicit evaluation
  ranks it above the observed competitors. Normal search still failed to make
  kitchen the leader within five seconds in three trials; search order remains
  the limiting step in this measurement.
- After `unseen move to kitchen` and `unseen is red`, a reading that adds no
  color remains ahead of the color-write reading. The write carries an existing-
  concept factor of 0.95, while the no-write reading has no such selection. In
  the subsequent color question, the leading unanswered raw weight was
  0.010330 versus 0.009813 for red. At that revision, the expected red answer failed.
  Recognition now evaluates new concepts both inside connections and without
  an outer connection. A root-only penalty is not used.

These historical diagnostic results do not justify changing expected answers or
adding word-specific compensation. The
[recognition validation](experiments/concept-recognition.md) records the later fix.
Concept selection and input-premise evidence retain the separate weight
transformations described in [scoring](scoring.md#world-weights).
