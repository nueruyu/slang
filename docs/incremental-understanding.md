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

## Execution repairs after the initial draft

The initial draft exposed five concrete integration defects, now covered by
regression tests:

1. Preview operand weights were reused even after binding a target in a world
   that had learned additional fields. Execution now discards preview allocation,
   binds targets, and reads ownership from that world's memory. A previously
   unknown meaning with facts is eligible as an existing meaning on that path.
   Query interpretations also read their current world's ownership.
2. Bound addresses were liable to be counted as additional lexical meanings.
   Requirements now retain the original meaning separately from the bound
   address. The maximum fitness over its bindings sets the meaning's allocation;
   an individual binding substitutes its own fitness using
   `u(s_bound) / u(s_max)`, where `u(s) = nu + (1 - nu) * s`.
   This is substitution of the same fitness factor, not another scoring rule.
   Missing-attribute alternatives remain available only where the field is
   missing. A regression varies identical referents from one to ten.
3. Reference weights preserved the peak rather than total group mass. They now
   normalize the existing/new groups, then distribute existing mass among
   referents. Parent and numeric-operation outcomes likewise distribute their
   plan's mass according to their revised semantic weights. The allocation is
   recorded in the generating input so replay does not lose or duplicate it.
4. Query answers also used peak normalization. A world with more answer choices
   could acquire extra total weight. Answers now sum to that world's allocated
   mass. This fixes the `unseen where` learning/reuse regression without changing
   the expected answer or combining answers across worlds.
5. Interpretations executed against the caller's original vocabulary snapshot
   could fail on introduced IDs. Their source definitions are now registered as
   empty vocabulary metadata during the public execution handoff. No learned
   facts are copied from another memory.

For conditional branches with raw log scores `l_j` and incoming mass `W`, the
allocation is `W * exp(l_j) / sum(exp(l_k))`. Separate branches and their facts
remain separate even when their computed results are equal.

## Complete-execution timing

Run `uv run python apps/evaluation/src/evals/bench_execution.py --repeat 3`.
Use `--profile --case reuse` for call counts and cumulative function times.
The same script can run against another checkout through `PYTHONPATH`.
Each case runs in a fresh process with a fresh engine. Vocabulary loading is
excluded from elapsed time. Total case time includes collecting result counts;
this matters for the baseline's lazily materialized interpretation report.
Process peak RSS includes Python and dataset loading. These values are distinct
from the earlier interpretation-only allocation measurements.

Three-run median total elapsed seconds on this container:

| Case | Main `aa194fb` | Initial draft `2461129` | Repaired implementation |
| --- | ---: | ---: | ---: |
| `red cup is light` | 0.024 | 0.121 | 0.115 |
| `unseen move to kitchen`, `unseen is red`, `unseen where` | 0.331 | 0.757 | 0.803 |
| `light light light light cup` | 0.139 | 0.106 | 0.087 |

For the three-input case, repaired median per-input times were 0.046, 0.520 and
0.249 seconds respectively. Medians of separate timings need not sum to the
median total. The repaired execution retains 11 then 329 worlds; the query
returns 533 answer candidates without changing those worlds. The initial draft
retained 11 then 257 worlds because it reused earlier operand allocations.
Process peak RSS was approximately 28 MiB on these short cases, not a bound on
longer input sequences. No pruning or worldline merging was introduced.

Profiling the same three-input sequence identifies the following costs.
Cumulative times overlap and must not be added; profiling itself adds overhead.

| Work | Observed calls | Why it grows | First optimization to test |
| --- | ---: | --- | --- |
| Resolve inherited attributes | about 10,000 | Repeated by parent discovery, matching and reads | Cache immutable definition resolution; key observed overlays by the relevant world-local facts. |
| Find parent candidates | 29 | Scans the vocabulary and resolves ownership again for repeated axis sets | Turn-local cache keyed by vocabulary, excluded IDs and owned-axis set. |
| Reevaluate input evidence | 373 evaluations / 340 revisions | Parent explanations revise prior comparisons within each world | Reuse pure comparison results for identical inputs and parent links; never pool world weights. |
| Resolve remembered semantic matches | 428 | Each query/update considers subjects in each world | Reuse dependency-indexed comparisons and immutable projections. |
| Resolve the semantic space for a world | about 4,000 | Repeatedly constructs parent-link keys and sometimes a whole space | Build the parent-link view once per immutable world snapshot and reuse it. |

The present cost is primarily execution and memory comparison, not just text
parsing. At larger scale, explicit products of referent choices and independent
worlds remain the fundamental growth term. Persistent common-prefix storage and
lazy enumeration could avoid repeated copying/materialization, but require
exact equivalence tests. They must not merge post-fork facts or change weights.
The cache improvements above are the lower-risk first step; they have not yet
been implemented in this repair.

The longer transfer case is a clear scaling counterexample: after
`dog moves red cup to garden` the repaired engine retained 168 worlds in about
0.46 seconds; the next `blue cup moved to kitchen` did not complete within the
remaining time of a 20-second process limit. Main completed both statements and
`red cup where` in approximately 0.031 seconds, retaining two worlds. This is a
performance limit of explicit expansion, not a reason to remove the additional
interpretations. The timeout is not an engine limit.

## Validation and remaining work

- Baseline full suite: 624 passed.
- Existing unit suite excluding packing and evaluation: **451 passed** after
  repair, versus 423 passed / 19 failed in the initial draft. This set now includes
  additional regression tests, so the test counts are not an unchanged cohort.
- Focused novelty, ownership, branch allocation and incremental tests: **49
  passed**. This overlaps the unit suite; the counts must not be added.
- Original closed-vocabulary semantic tests now explicitly select declared
  interpretations. Their semantic assertions remain. Reference and query weight
  tests were updated to assert total mass, replacing the old peak assumptions.
- The learning/reuse answer assertions remain unchanged and pass after fixing
  query normalization. The separate-memory vocabulary handoff is tested too.
- The full suite is **not verified**. A diagnostic run exited with code 139 while
  emitting its timeout traceback. A separate bounded integration run reported
  four failures in `test_compound_memory.py`: its assertions select the first
  reading or require an exhaustive closed-vocabulary set of worlds/values.
  Those integration assertions have not yet been migrated. Longer cases also
  need bounded performance measurements before claiming a full run is practical.

Statement execution still happens at explicit boundaries. Existing
expression/statement restrictions and target-sharing flags remain; this repair
is not a claim that the whole possibility model has been replaced.

The former private `_optimization/_packing.py` path is no longer used by
`Engine`. It remains temporarily for its existing reference tests while the
replacement is incomplete. Remove or migrate it before promoting this draft to
the completed replacement. The PR remains a draft pending broader integration
validation and the remaining model work, not because retaining more possibilities
is itself a defect.
