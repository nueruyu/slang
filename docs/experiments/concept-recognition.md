# Concept-recognition validation

The [remaining-failure classification](remaining-failures.md) follows up on the
129 failures below using the committed implementation and larger budgets.

Base: `426c180`, with the request-budget changes in the working tree. This report
compares the state before and after moving existing/new interpretation weights
from operand evaluation to concept recognition. Dataset: `spatial-world`.
Equations and boundaries are specified in
[possibility evaluation](../possibility-evaluation.md#concept-recognition).

## Prediction and implementation

A fitting existing interpretation lowers the weight of a new concept covering
the same input, including when neither has an outer slot. A known compound can
supply that interpretation. When no existing interpretation fits, novelty stays
at one. The existing novelty floor remains 0.05; semantic comparison and memory
selection formulas are unchanged.

The initial contrasting tests failed before the change. They now cover standalone
concepts, compounds, missing fields, nested recognition, independent worlds, and
ordinary, incremental, budgeted and direct-core execution. Shared choices cannot
combine incompatible fields to invent a fitting interpretation.

Two implementation choices keep recognition lazy: stop a comparison when its
fitness reaches one, and interleave independent pending comparisons. Neither
changes raw factors or removes alternatives. Twenty independent binary choices
are tested without expanding their million complete combinations for recognition.

## Small exhaustive examples

The weights below belong to the strongest individual world for each answer;
equal answers from different worlds are not added together.

| Input, then question | Answer | Before | After |
| --- | --- | ---: | ---: |
| `cup is red`; `cup what-color?` | Red | 0.223529 | 0.421286 |
| Same | Unanswered | 0.235294 | 0.022173 |
| `cup at garden`; `cup where?` | Garden | 0.270078 | 0.623974 |
| Same | Unanswered | 0.284293 | 0.032841 |

The red and garden answers now lead. New-concept interpretations remain present.
The corresponding input world counts remain 14 and 10, respectively.

## Tests and limits

- Related tests: 147 passed with unrestricted execution; Ruff passed.
- Whole suite, seed zero and 1,000 steps per finalized request: 718 passed,
  129 failed in 37.85 seconds. Before recognition changed: 670 passed, 150 failed.
- Of the original failures, 25 now pass. Four previously passing tests fail.
  Test expectations were not relaxed to obtain these results.
- The test count increased by 27. The previous failure categories
  remain a baseline, not a fresh classification of every remaining assertion.

The four newly failing cases are:

| Input and assertion | Finding | Follow-up |
| --- | --- | --- |
| `white mouse at garden`; `white computer-mouse at kitchen`; ask `white mouse where?`, expecting unknown | Kitchen leads at 1,000 steps. The original expectation passes at 10,000. | Bounded search quality remains insufficient for this dialogue; do not treat the short-budget ranking as exhaustive. |
| `dog is not not at red`; `blue is not not at kitchen`, requiring the corresponding location worlds | The second input has no evaluated reading at 1,000 steps. Both assertions pass at 10,000. | Recognition of the first selected combinations can still delay useful interpretations within packed alternatives. Independent-root interleaving alone does not solve this. |
| `mouse is white`; ask `computer-mouse what-color?`, expecting unknown | White leads, including exhaustively. The test assumes agreement across retained senses, while the current output rule ranks individual worlds. | Separate alternative retention from the output-ranking assertion; retain explicit world-isolation checks. |
| Publish device at garden and animal at forest; read `mouse belongs in office`; ask `mouse where?` twice | Both queries return identical candidates. The assertion rejecting any office candidate fails; broader input interpretations can introduce location. This also occurs exhaustively. | Scope the no-rescoring invariant to its intended input interpretation; test broader interpretation retention separately. |

These search limits are not resolved by the recognition correction. Default
execution and CI remain unrestricted; this report does not claim that CI passes
or that every long-input performance problem is solved.

Reproduce the whole-suite comparison with:

```sh
PYTHONHASHSEED=0 uv run pytest -q -p evals.pytest_budget --evaluation-steps=1000
```

The retained baseline failure IDs and classifications are in
[failure-analysis.json](step-budget/failure-analysis.json). The current test delta
is in [concept-recognition-results.json](concept-recognition-results.json).
