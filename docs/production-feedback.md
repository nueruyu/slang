# Production semantic feedback

Ordinary, incremental and budgeted text requests use the same prefix feedback.
Core computes provisional weights from recognition, concept selection and meaning
comparisons; language uses those weights to select work. The meaning model and
final weight equations are unchanged. Preview does not publish memory or add its
priority to the final weight a second time.

The default prefix slice advances once before observing the next word. This is
work allocation, not a candidate cutoff. Unvisited interpretations remain in the
deferred chart; complete enumeration is not a gate before returning an answer.
Priorities use the selected world's memory, and incompatible worlds stay separate.

## Measured scope

Leading-answer latency, pytest duration and CI duration measure different things.
Latency includes preparation, evaluation and result retrieval, but excludes data
loading. Pytest time includes tests; CI also includes installation and evaluation.

The eight-modifier comparison asks `light light light light light light light
light cup where?`. Every modifier must participate in the leading kitchen answer;
returning kitchen through a different interpretation is insufficient.

Historical production-integration measurements used three fresh-process trials,
hash seed zero, a three-second allowance and 5 ms polling. Expected answers
inspected results without guiding exploration. The complete-chart reference used
the same meaning and weight rules. Median latency was:

| Initial cup | Complete chart | Production feedback |
| --- | ---: | ---: |
| Lightweight, at kitchen | Not reached within 3 s (0/3 trials) | 0.764 s (3/3) |
| Bright, at kitchen | 2.474 s (3/3) | 0.429 s (3/3) |

These are recorded measurements, not current performance guarantees. Re-run the
[benchmark commands](development.md#performance-checks) to evaluate a revision.
Raw historical traces remain in Git history; new results belong in `reports/`.

## Limits and validation

Budgets are cooperative: one advance may contain an expensive local scan or
combination expansion. A three-second allowance previously returned in
3.00–3.24 seconds. No hard wall-clock guarantee or optimal discovery order is
claimed. Multi-world scheduling and bounded-search answer quality remain concerns.

The test-layer revision `d049672` ran with hash seed zero and 1,000 steps per
finalized request: **845 passed, 16 failed, 48.53 seconds**. The same failures
remained from the 78.35-second baseline. This reduction came from separating core
rule tests from language exploration, not faster inference or relaxed budgets.
The suite is not green. Ordinary execution, learning and reuse, incremental
feedback, small exhaustive comparisons, and budget resumption retain coverage.
