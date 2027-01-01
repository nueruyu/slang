# Remaining failures after concept recognition

Revision: `b4cafcf`. The 129 failures from the 1,000-step run were replayed with
hash seed zero and unchanged assertions. All 129 reproduced. At 10,000 steps,
16 passed and 113 failed. The four-negation case also passed at 100,000 steps.
The larger budgets are diagnostic; they do not change the default or establish
an acceptable production latency.

Classification concerns each test's first failing assertion. A test-side failure
does not certify the production behavior or assertions after that failure.

| Cause | Tests | Evidence and response |
| --- | ---: | --- |
| Incorrect premises or obsolete expectations | 95 | Assertions require a fixed reading count, a fact in every world, an old weight distribution, or rejection of every unfamiliar interpretation. Isolate the intended interpretation and test alternative retention separately. |
| Exhaustive equivalence under a finite budget | 9 | Different paths do different work per step. These tests require identical complete worlds and weights after an equal budget. Four pass at 10,000 steps; use small exhaustive fixtures for equivalence. |
| Test-construction errors | 2 | One calls `len` on an iterator. Another rebuilds memory without recording which concepts were introduced dynamically. |
| Insufficient exploration for the required result | 13 | Twelve pass at 10,000 steps and one at 100,000. Useful results need not wait for exhaustive evaluation; their current discovery order is insufficient at 1,000. |
| Exploration and test premises both contribute | 7 | More work reaches missing values or worlds, then a later check rejects valid additional interpretations or compares normalized weights across different alternative sets. Repair both concerns independently. |
| Ambiguous language with a single expected interpretation | 3 | Two key examples and one mouse question remain failing exhaustively. Controlled interpretation probes pass, as described below. |
| Total | 129 | No expected answer or production formula was changed in this investigation. |

The complete classification, inputs, failed checks and per-request work are in
[remaining-failures.json](remaining-failures.json). The original
[recognition comparison](concept-recognition.md) remains the before/after record.

## Confirmed test-side causes

- `red cup` is tested by selecting the first returned interpretation and requiring
  its label to be exactly `cup`. A new interpretation can precede it without
  violating the meaning of the known reading.
- Several learning helpers index a parent entry in every world. A world that
  does not recognize or describe that subject legitimately has no such entry.
- The device/animal evidence test expects 0.622459 for the device world. Its actual
  overall weight is 0.556796; conditioning on the two worlds in the test's formula
  gives exactly 0.622459. The same check agrees at input confidence zero and one
  half. The expectation omits other retained worlds from its denominator.
- The nested numeric comparison has 126 worlds in its reconstructed reference
  memory and 950 in normal execution. A reference made from the complete memory
  snapshot retains the 26 dynamically introduced concept IDs and produces the
  same 950 worlds and weights. Both runs finish exhaustively with 586 readings.

These findings justify correcting the test premises, not deleting assertions
about memory isolation, operation results or weight preservation.

## Exploration affects answers, not only completion flags

For `unseen move to kitchen`, then `unseen is red`, then `unseen where`, a probe
has the following strongest individual answer weights:

| Budget per input | Kitchen | Unanswered | Leading result |
| --- | ---: | ---: | --- |
| 1,000 | 0.122000 | 0.878000 | Unanswered |
| 10,000 | 0.012791 | 0.011821 | Kitchen |

Normalization is over a different explored set in each row; compare ranks
within a row, not magnitudes across rows. At 1,000 steps the red statement has
also not finished exploration, so this is not solely a question-search effect.
At 10,000 the statement finishes and the question supplies the target while
other question alternatives remain pending.

The four-negation test supplies `dog is not not not not at red`, followed by
`blue is not not not not at kitchen`. The former completes in 36,639 steps. With
100,000 steps the latter supplies the required location while exploration is
still pending. Counting incomplete exploration as failure is not the criterion;
the missing applicable result at the smaller budget is the issue.

## Three exhaustive ranking failures

### Key: two input orders

Input contains `key at office` and `drum is at library`, followed by
`where is key?`. The vocabulary defines both the noun key and the importance
modifier. Consequently, the first input retains both a location assertion and
an interpretation that does not assert the key's location.

For one order, the strongest unanswered world has only the drum's location. Its
prior weight is 0.301846. The world also remembering the key at office has prior
0.286210. Their query factors are 0.9482 and 0.95, respectively; their raw answer
weights are 0.286210 and 0.271899. The unanswered result therefore leads even
after exhaustive evaluation. This is not evidence that `is` is compared as a
noun or that numeric meaning comparison ignored the key.

Restricting `key` to its noun sense in a diagnostic fixture makes both input
orders answer office. The operator invariant should use that controlled fixture;
the unqualified wording can separately measure interpretation ranking.

### Mouse: question attachment

After `white mouse at garden`, the question `mouse at garden what-color?`
retains both a request for the mouse's color and a request for the color of a
newly interpreted garden. In the same world, their raw answer weights are
0.384538 for white and 0.404776 for unanswered. The mouse interpretation has an
exact remembered match and factor 0.95; the other request has no remembered match
and the current answer path carries its incoming factor unchanged.

Supplying only readings that ask for the mouse's color returns white. The full
sentence does not isolate the operand being tested. Fix the operation test's
premises and retain the broader sentence as a ranking case. These observations
alone do not justify changing meaning-comparison equations or adding a penalty
for these particular words.

## Priority

1. Correct the 106 test-side failures and the test portions of the seven mixed
   cases. Use declared operands and worlds for invariants; do not lower useful
   answer targets or force every world to share a fact.
2. Keep bounded answer tests for the 13 exploration cases and the seven mixed
   cases. Improve discovery order inside packed alternatives and across memory
   worlds; do not require exhaustive search before returning a useful result.
3. Evaluate the three ambiguous language cases separately. Their controlled
   versions pass; they do not currently demonstrate a semantic arithmetic bug.
