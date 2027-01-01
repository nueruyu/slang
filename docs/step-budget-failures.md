# Failure analysis under an exploration budget

This is the baseline before the concept-recognition correction. Its counts and
scores are historical; see the [follow-up validation](experiments/concept-recognition.md)
for the changed results and remaining failures.

The original 150 failures are not 150 incorrect answers. Classifying each test by its
first failing check gives the following result. Later assertions have not been
certified by removing or relaxing that check.

| Category | Tests | Finding |
| --- | ---: | --- |
| Answer or useful-candidate quality | 38 | The expected answer or an applicable interpretation is not reached or does not lead. |
| Obsolete expectations about interpretations, worlds or weights | 93 | The test excludes retained new-concept interpretations, assumes a fact in every world, or uses an obsolete weight expectation. |
| Exhaustive equivalence under a work budget | 9 | Different execution routes are required to enumerate identical results and normalized weights after an equal number of steps. |
| Both candidate reachability and obsolete expectations | 8 | The small budget misses a known candidate; more exploration also exposes additional possibilities that the test rejects. |
| Test API or fixture mismatch | 2 | One test calls `len` on a generator; another loses dynamically registered concept metadata in its comparison fixture. |

The individual test IDs, failed checks, categories and follow-up measurements are
recorded in [failure-analysis.json](experiments/step-budget/failure-analysis.json).
No production behavior, data definition or test expectation was changed for this
analysis.

## Verification

- Replaying the same 150 tests with 1,000 steps per request reproduces all 150
  failures. With 10,000 steps, 12 pass and 138 fail. Of the 12 recoveries, eight
  are exhaustive-equivalence tests, three are answer/interpretation-quality
  checks, and one is a mixed candidate-retention check.
- The ninth exhaustive-equivalence test passes at 100,000 steps. These tests
  should retain exhaustive comparison on small controlled inputs; their failure
  under equal step counts is not evidence of different semantic calculations.
- All 67 failures whose original requests finished before exhausting the budget
  also fail on revision `426c180`, before the budget changes, with unrestricted
  execution. They are not introduced by request finalization.
- Among the 38 answer/interpretation-quality failures, 18 still fail after all
  their requests finish exhaustively at 10,000 steps. Three pass. The remaining
  17 still fail with some exploration unfinished. A larger allowance alone does
  not resolve the quality problem.

Replays use hash seed zero and the same datasets and test parameters. The
classification concerns the failed assertion, not a guarantee that the whole
test will pass after its fixture or assertion is corrected.

## A confirmed answer-quality problem

Input: `cup is red`, followed by `cup what-color?`.

| Candidate | Strongest normalized weight after exhaustive evaluation |
| --- | ---: |
| Unanswered | 0.235294 |
| Red | 0.223529 |

The query takes 1,038 steps to exhaust. It still returns `unknown`; this is not
caused by stopping at 1,000 steps. The same symptom occurs for blue, white and
gold-color questions.

The first input has a reading that treats the whole phrase as a newly named
concept and writes no cup color. Such no-update worlds and the ordinary red-cup
world each retain weight 0.281690. Reading the no-update world produces an
unanswered candidate with factor one. Matching the remembered red cup receives
the ordinary existing-concept factor 0.95. Thus the unanswered world outranks
the known answer. Final normalization does not change that ordering.

An explicitly supplied cup-color fact produces a leading red answer, which
separates this issue from numeric color comparison. Retaining the alternative
reading is allowed; its relative weight is the issue. Removing those worlds or
adding a word-specific answer correction would conceal it.

The complete observations and weights are in
[failure-probes.json](experiments/step-budget/failure-probes.json). The probes
with no step cap still have a three-second time budget; their exhaustiveness
flags distinguish complete cases from censored ones.

## What is wrong with the test expectations

The 93 expectation failures split into three groups:

| Test assumption | Tests | Example |
| --- | ---: | --- |
| Only the formerly known readings exist | 42 | `red cup at kitchen` must have exactly two readings, or an unfamiliar phrase must have none. |
| A fixed world set or a universal fact | 38 | Every world must assign a parent to `unseen`, or exactly four worlds must survive a later input. |
| A former normalization or weighting rule | 13 | Device/animal weights are normalized as though they were the only two alternatives. Some helpers also pool equal values or reconstruct the retired exponential concept-selection formula. |

For example, the device interpretation of `mouse belongs in office` has weight
0.308038 instead of the test's 0.622459. There are now 18 worlds. Conditioning on
the two worlds used in the test's calculation yields exactly 0.622459. The same
conditional calculation matches at input confidences zero and one half. That
particular discrepancy is the expected denominator, not a different evidence
calculation.

These tests must not simply accept any output. Test the intended operation on
explicit operands and worlds, then separately test alternative retention and
the quality of the leading interpretation. A high-quality answer is not proof
of branch isolation, and full candidate equality is not a bounded-answer test.

## Two test-construction errors

The nested numeric comparison rebuilds its reference memory from the vocabulary
without retaining which concepts were dynamically introduced. Its reference
has zero introduced concepts; normal execution has 26. It therefore compares
126 worlds against 950. Preserving the same heap state in the reference produces
950 worlds with matching weights and the same 586 readings, without changing
the inference implementation.

The other test calls `len(memory.parents())` although that API returns an
iterator. It raises before reaching the update it intends to verify.

## Recommended order

1. Trace and correct how no-update/new-concept readings receive their relative
   weight. Keep the simple color-answer regression visible, including exhaustive
   execution, so search limits cannot mask the problem.
2. Correct test fixtures and obsolete assumptions without lowering answer
   targets. Keep exhaustive rules in small core examples and bounded answer
   quality in language examples.
3. Improve search priority for the remaining useful candidates that are not
   reached within budget. Budget exhaustion remains normal termination; raising
   every test's allowance is not a substitute for this work.
