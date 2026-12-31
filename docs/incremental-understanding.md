# Incremental understanding experiment

Status: **draft implementation; not ready to merge**. This document describes
the experiment on `inference/incremental-concepts`, not a completed replacement
of the possibility model. The baseline is main at `aa194fb`.

## Intended rule and current implementation

Keep possible meanings of words and contiguous groups of words while reading
an observation. When operands become available, form the resulting meaning.
Use that meaning as the operand of an enclosing operation. Do not compare an
operator's identity with its target merely because the operator has a concept ID.

`Engine.begin()` returns an `Understanding`. Its `add(token)` method retains
the chart and previously formed meanings. `feed(text)` accepts chunks ending
at token boundaries; it is not a character-stream tokenizer. `finish()` or
sentence punctuation executes the retained interpretations independently.
Calling `finish()` again does not publish another observation.

The current implementation forms expression results incrementally, but still
defers statement execution to those explicit boundaries. It therefore does not
yet implement the full intended unification of expression and statement results.
The core remains independent of words and punctuation.

Known words also retain a new-concept interpretation. Contiguous multiword
spans can be new concepts without a proper-name exception. Introduced vocabulary
IDs are shared metadata; facts are still written to separate worldline memories.
No incompatible worldline facts are merged.

## Operand fitness and novelty

For required attribute IDs \(A\) and a meaning's inherited and directly declared
attribute IDs \(F\), the initial operand fitness is

\[
s=\mathbf{1}[A\subseteq F].
\]

An empty declared attribute counts as owned. A missing attribute does not.
Fitness is measured before inferred attributes are added. An interpretation
that introduces the missing attributes remains available.

For existing meanings with fitness \(s_i\), let \(s_*=\max_i s_i\) and
\(0<\nu<1\). The experiment uses \(\nu=0.05\):

\[
u_E=\nu+(1-\nu)s_*,\qquad
u_N=\nu+(1-\nu)(1-s_*),
\]
\[
p_E=\frac{u_E}{u_E+u_N},\qquad
p_N=\frac{u_N}{u_E+u_N}.
\]

These are normalized weights, not empirically calibrated probabilities.
Existing candidates divide \(p_E\) proportionally to
\(\nu+(1-\nu)s_i\). Newly named meanings and inferred-attribute meanings
divide \(p_N\) equally in the current experiment. With no existing candidate,
the new group has weight one. With no inferred candidate, the existing group
is renormalized to one.

Thus one or one hundred equally fitting existing candidates have the same
total existing/new allocation. At maximum fitness the new share is
\(0.05/1.05\), approximately 4.76%; at zero fitness it is approximately 95.24%.

Within an interpretation, distinct operand choices multiply:

\[
W=\prod_r w_r,\qquad \log W=\sum_r\log w_r.
\]

Reusing a compiled subexpression retains its requirements; identical
requirements are counted once. A newly named whole observation without an
outer operand currently receives a factor \(\nu\). This is provisional: it
has not been established as equivalent to the full grouped allocation above.

## Growth measurements

The same `apps/evaluation/src/evals/bench_incremental.py` was run against both
checkouts with the spatial-world dataset and fresh engines. Times and Python
allocation peaks cover interpretation only, excluding dataset loading and
memory execution. World counts are measured separately after execution. They
must not be confused with interpretation counts or process resident memory.
These are single runs, not performance guarantees.

| Input | Interpretations before / after | Worlds before / after | Interpretation time before / after | Allocation peak before / after |
| --- | ---: | ---: | ---: | ---: |
| `cup` | 1 / 3 | 1 / 1 | 1.3 / 16.5 ms | 3.8 / 81.6 KiB |
| `red cup is light` | 4 / 35 | 2 / 62 | 100.3 / 152.4 ms | 66.7 / 276.2 KiB |
| `light light cup` | 4 / 22 | 1 / 1 | 63.6 / 96.3 ms | 64.9 / 215.8 KiB |
| `light light light light cup` | 16 / 114 | 1 / 1 | 459.2 / 609.8 ms | 163.4 / 609.1 KiB |
| `red blue is red` | 3 / 34 | 1 / 28 | 28.2 / 124.1 ms | 48.7 / 261.6 KiB |

The change **does not solve possibility explosion**. It retains alternatives
previously absent, so the actual count increases. Sharing completed expression
calculations reduces repeated work but does not reduce the number of worldlines.
There are quadratically many contiguous spans even before combining their
meanings; explicit combinations can still grow exponentially. The memory
executor still enumerates independent worlds across observations.

The benchmark's timeout reports a failed measurement; it does not prune the
model. No beam limit, word-specific cap, or worldline merge was introduced.

## Validation and remaining blockers

- Baseline full suite: 624 passed.
- Added novelty, operand and incremental tests: 39 passed. They include actual
  multiword new-concept readings, chunk equivalence, boundary publication,
  cached versus uncached operations, and operator/target separation. The
  `silver` research fixture explicitly supplies its modifier definition.
- Existing unit suite excluding packing and evaluation: 423 passed, 19 failed.
  Several tests assume exactly one closed-vocabulary reading or require every
  world to contain the same facts. They need scope-aware assertions that retain
  their original semantic invariants; the failures have not been waived.
  Other failures concern introduced vocabulary and learned-parent reuse and
  still require investigation.
- A full changed-suite run was interrupted after early failures and sustained
  expansion in integration tests. There is no completed full-suite result.
- Ruff passes. Existing test targets were not changed to hide regressions.

Self-review found the following incomplete integration, beyond runtime cost:

1. Operand fitness currently reads the formed/declared meaning, not the
   branch-specific bound target after memory lookup. It must be checked against
   learned attributes on each worldline.
2. Candidate-count independence is tested for the local novelty allocation.
   The later reference and inferred-parent branching still use their existing
   weight machinery. End-to-end allocation is not yet guaranteed independent
   of those branch counts. The local formula alone is not proof of correctness.
3. Inferred ownership is recorded in interpretation metadata, while existing
   execution also infers attributes. The distinction between inferred and
   unsupported existing readings is not fully carried through execution.
4. Existing expression/statement restrictions and target-sharing flags remain.
   They have not been silently reinterpreted as the final model.
5. Dynamic vocabulary extends `engine.knowledge`; passing interpretations to
   a separate memory built from an older knowledge snapshot can fail on new
   IDs. The public handoff contract needs resolution and regression coverage.

The former private `_optimization/_packing.py` path is no longer used by
`Engine`. It remains temporarily for its existing reference tests while the
replacement is incomplete. It is not an alternative production scoring rule;
remove or migrate it before promoting this draft to the completed replacement.

Next work is to carry operand choices through branch-local execution and prove
their weight allocation end to end, then migrate closed-vocabulary assertions
without weakening semantic invariants. Storage optimization must preserve those
results and independent memories. Finishing these steps is required before
claiming the agreed design is implemented.
