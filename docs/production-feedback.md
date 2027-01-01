# Production semantic feedback

The ordinary language runtime now uses the prefix feedback previously confined
to evaluation tools. Batch, incremental and budgeted requests use the same
source. Core computes provisional weights from existing recognition,
concept-selection and comparison rules; language extends text prefixes using
those weights. Neither the concept model nor the final weight equations change.

The deferred chart retains interpretations not visited by prefix extensions.
It is not a required full-search gate before an answer. Explicit chart and
complete-interpretation inspection remain exhaustive diagnostic operations.

## Time measurements

These quantities must not be confused:

| Quantity | Start and end |
| --- | --- |
| Leading-answer latency | Input preparation starts until the intended interpretation contributes a leading answer |
| Pytest duration | The specified local test command starts and finishes |
| CI duration | The remote workflow, including setup, tests and evaluation commands |

The preceding 1,000-step local suite recorded 37.85 seconds,
718 passes and 129 failures. Its remote CI still used unrestricted `uv run pytest`.
That local duration was not evidence that CI completed in the same time.

## Eight-modifier comparison

Input: eight `light` words followed by `cup where?`. The checked interpretation
must apply every modifier to the cup and contribute a leading kitchen answer.
Merely returning kitchen through another interpretation does not pass this check.

Each method runs in a fresh process with hash seed zero. Data loading and explicit
initial memory are excluded; preparation, evaluation and result retrieval are
included. Three trials per condition use a three-second search allowance and
5 ms polling. Expected answers only inspect results and never guide search.
The reference uses the preceding complete-chart input path with the same current
meaning and weight rules. Times below are medians.

| Remembered cup | Complete-chart reference | Production feedback | Successful trials |
| --- | ---: | ---: | --- |
| Lightweight, at kitchen | Not reached within 3 s | 0.764 s | Reference 0/3; feedback 3/3 |
| Bright, at kitchen | 2.474 s | 0.429 s | Both 3/3 |

Brightness latency falls by about 83 percent. The lightweight reference is
time-censored, so no exact speedup ratio can be calculated. These results concern
leading-answer latency, not full enumeration, pytest or CI duration. The prototype
used a different per-prefix time slice; its old timing is not the production result.
The compact measurements are in
[production-feedback-latency.json](experiments/production-feedback-latency.json).

```sh
uv run python -m evals.bench_continuation --facts docs/experiments/continuation/weight-facts.json --methods baseline feedback --expected-modifier light_weight_property --trials 3 --seconds 3
uv run python -m evals.bench_continuation --facts docs/experiments/continuation/brightness-facts.json --methods baseline feedback --expected-modifier light_brightness_property --trials 3 --seconds 3
```

## Execution policy and limits

The default prefix slice is one advance. It controls work allocation only;
it is not a one-candidate cutoff, a meaning factor or a calibrated optimum.
A trial with eight advances per prefix spent more work on alternatives before
observing the next word. One advance preserves the leading continuation and
defers competitors without deleting them. The request budget charges advances to semantic evaluation. Prefix
inspection does not publish memory, and final execution does not multiply the
provisional weight into the completed weight a second time.

Value-dependent priorities are computed in the selected memory world. Distinct
worlds are not merged. Shared input preparation now resumes one retained stream;
interleaved worlds cannot append the same input repeatedly. A regression test
reproduced that integration defect before it was fixed.

One advance can still include a local scan or combination expansion. In the
three-second trials the feedback calls returned in 3.00–3.24 seconds. This is
cooperative budgeting, not a hard wall-clock guarantee. Multi-world scheduling
and the remaining local scans still require optimization. Prefix feedback alone
does not establish good ranking for every ambiguous sentence.

CI now supplies 1,000 steps per finalized request to pytest and the evaluation
commands. Exhaustion returns evaluated candidates normally; ordinary assertions
still determine test success. Small complete-result equivalence checks resume
to completion explicitly. The request allowance does not establish a green suite.

## Test validation

With hash seed zero and 1,000 steps per finalized request, the complete local
pytest command finished in **83.43 seconds: 735 passed, 120 failed, 855 total**.
The 79 focused checks covering production feedback, incremental input, reference
equivalence, budgets and resumption all passed within that run. Ruff also passes.

Relative to the preceding 847-test run, thirteen failing tests now pass and four
previously passing tests fail. Eight production checks were added. Expected
answers were not adjusted to recover those four results. Their assertions concern
two unsupported-query responses, negative updates to every matching target, and
publication during three-example parent learning. The bounded execution changes
which interpretations are reached; this does not establish that the tests are wrong.
At 10,000 steps the parent-learning test passes. Both unsupported-query checks
still fail, and the negative-target test reaches a later assertion about other
worlds. Those three are not resolved by increasing this budget. Their expected
results remain unchanged. The minimal-world CLI evaluation also completes with
1,000 steps per request: all twelve turn expectations across five cases pass.

The local suite is slower than the preceding 37.85-second bounded run. Prefix
semantic feedback improves the measured long-input answer latency but adds work
to ordinary requests; it has not restored the old suite duration. These numbers
do not measure the whole remote CI workflow or establish that its tests pass.
The comparison and first failing assertions are recorded in
[production-feedback-tests.json](experiments/production-feedback-tests.json).

```sh
PYTHONHASHSEED=0 uv run pytest -q -p evals.pytest_budget --evaluation-steps=1000 --evaluation-trace=reports/ci-test-steps.jsonl --junitxml=reports/ci-tests.xml
uv run ruff check .
```
