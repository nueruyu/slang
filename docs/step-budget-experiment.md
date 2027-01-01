# Evaluation budgets

A request finishes normally when it exhausts its exploration budget. It returns
the evaluated candidates and retains evaluated statement worlds for subsequent
inputs. Those worlds keep separate facts. Exhaustiveness is reported, but is
not a condition for success. Explicit resumable execution can still pause.

This experiment changes stopping and finalization, not meanings, weights or
search order. The baseline is local revision `426c180` (the same tree as PR #125
revision `67bc840`). Production defaults and CI were unchanged in that trial.
CI now supplies a request budget; see [production validation](production-feedback.md).

A step advances cooperative work once, including phase and completion checks.
Preparation and both evaluation phases share the allowance. It is not one
worldline or one semantic comparison; a local scan can still occur inside a
step. Measurements use hash seed zero. Finalization and cleanup are included
in elapsed time.

## Test results

With a default allowance of 1,000 steps **per request**, all 820 tests returned
in 34.99 seconds: 670 passed and 150 failed their ordinary checks. No test was
failed or skipped merely because its budget was exhausted. Of the 106 tests
that received nonexhaustive executions, 23 passed and 83 failed.

The earlier unrestricted suite did not finish within 120 seconds. These figures
measure pytest, not the entire CI workflow. They do not establish a green suite
or attribute the remaining failures to this change. Tests expecting every
alternative or exact exhaustive weights need to be distinguished from tests
of leading-answer quality; their expectations were not changed in this trial.
The [failure analysis](step-budget-failures.md) classifies all 150 failures and
checks them with larger budgets and the preceding revision.

The focused budget, lifecycle and deferred-execution checks pass together:
64 tests. They cover returning an answer before the remaining search finishes,
retaining two incompatible worlds with equal normalized weights, reusing their
memory in a later question, zero-work requests, cancellation, and equivalence
after exhaustive resumption. Budget exhaustion no longer prevents later inputs
from executing.

## Why requests use many steps

The retained traces use the same 1,000-step request budget as the suite.
Counts describe evaluated interpretations and outcomes, not real-world entities.

| Test and inputs | Observed work | Reason |
| --- | --- | --- |
| Ball location: `ball move to a`, `box move to b`, `ball where?` | The statements retain 9, then 113 worlds. The question returns 46 answer candidates at the budget boundary and passes. | Existing/new concepts and assignments produce separate memory worlds to query. |
| Multiple requested attributes: `cup is red`, `cup where what-color?` | The statement retains 14 worlds. The question evaluates 45 interpretations and 50 answers within its budget; the test passes. | Both requested attributes and the alternative interpretations are evaluated in the preceding worlds. |
| World isolation: `red cup at garden`, `blue cup at kitchen`, `cup is red`, `red cup at office` | The first statement retains 59 worlds. Each later request uses 1,000 steps and returns normally. The final assertion fails because its expected unique subject is absent. | Repeated assignments and new-concept interpretations multiply across inputs. The test constructs an isolation premise through ambiguous language. |
| Parent learning: `unseen move to kitchen`, `unseen is red`, `unseen is light` | The first input retains 11 worlds. The next two reach their budgets. The test fails when an expected parent assignment is absent from a returned world. | Concept assignments, inferred attributes, parent hypotheses and the two meanings of light combine. |
| Packed versus explicit `light light cup is red` | The explicit route finishes in 965 steps with 245 outcomes; packed execution stops at 1,000 with 21 outcomes. | This test compares exhaustive facts and weights; equal step allowances do not imply equal exploration in different implementations. |

Large numeric contradictions are not needed for this growth. Ordinary lexical
ambiguity and successive memory assignments suffice. Small controlled premises
are suitable for exhaustive isolation and equivalence checks; bounded language
examples should check whether useful candidates were found.

## Leading-answer quality

Each row uses three trials; times are medians. Dataset loading and explicit
initial facts are excluded. Targets only inspect the returned results and do
not guide or stop search. All tied leading values must match the target.

| Case | No step limit | 1,000 steps | Target leads |
| --- | ---: | ---: | --- |
| Known cup location | 7 ms | 6 ms | Both, 3/3 |
| Red cup location | 13 ms | 13 ms | Both, 3/3 |
| Learn unknown location and ask it | 35 ms | 36 ms | Both, 3/3 |
| Learn unknown location and color, then ask location | 940 ms | 145 ms | Both, 3/3 |
| Ball location with an intervening box observation | 301 ms | 94 ms | Both, 3/3 |
| Eight light modifiers, lightweight memory | 5-second budget exhausted | 71 ms, no answer | Neither |
| Eight light modifiers, brightness memory | 5-second budget exhausted | 71 ms, no answer | No step limit: 3/3; capped: 0/3 |

The first five no-step-limit searches are exhaustive. The two eight-modifier
baselines are time-censored, so they cannot establish a full-search speedup.
A fixed step budget stops work but does not fix candidate priority. The separate
feedback-search prototype is not enabled by this experiment. These probes test
leading answer values, not whether every modifier is represented correctly.

The two multi-input answer probes use a single request: an evaluated world can
reach the next input before its siblings finish. Sequential test traces above
instead finalize each request and use its retained worlds in the next request.
Both modes use the same evaluator and keep worlds separate.

## Reproduction

```sh
PYTHONHASHSEED=0 uv run pytest -q -p evals.pytest_budget --evaluation-steps=1000 --evaluation-trace=reports/step-traces.jsonl --junitxml=reports/step-suite.xml
PYTHONHASHSEED=0 uv run python -m evals.bench_steps docs/experiments/step-budget/cases.json --max-steps 1000 --report reports/step-budget.json
```

Raw results and selected traces are in [experiments/step-budget](experiments/step-budget/).
The 1,000-step allowance is an experimental setting, not a semantic constant or
a validated universal default. Explicit test budgets and resumable diagnostic
calls retain their specified behavior.
