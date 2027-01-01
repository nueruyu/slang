# Incremental understanding experiment

Status: **draft implementation; not ready to merge**. This document describes
the experiment on `inference/incremental-concepts`, not a completed replacement
of the possibility model. The baseline is main at `aa194fb`.

The evaluation architecture is specified in [possibility evaluation](possibility-evaluation.md),
with [shared terminology](terminology.md). Its implemented and remaining portions are listed there.

## Initial draft behavior

The paragraphs below describe the initial draft. The current branch instead
prepares relations without numeric compilation and uses the resumable API
in [possibility evaluation](possibility-evaluation.md#implementation-and-api).


Keep possible meanings of words and contiguous groups of words while reading
an observation. When operands become available, form the resulting meaning.
Use that meaning as the operand of an enclosing operation. Do not compare an
operator's identity with its target merely because the operator has a concept ID.

`Engine.begin()` returns an `Understanding`. Its `add(token)` method retains
the chart and previously formed meanings. `feed(text)` accepts chunks ending
at token boundaries; it is not a character-stream tokenizer. In the initial
draft, `finish()` or punctuation executed retained interpretations immediately.
The current implementation retains sources at punctuation and evaluates their
continuations lazily through `Understanding.evaluate()`. `finish()` uses the
same evaluator without a budget. Calling it again does not publish another input.

The initial draft formed expression results incrementally, but deferred statement execution to those explicit boundaries. It therefore did not
implement the full intended unification of expression and statement results.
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

For nested operands, a candidate here is a local relational choice, not every
combination of its descendants. The [nested relation contract](possibility-evaluation.md#nested-relation-choices)
defines that boundary and the hand-calculated regression examples. Compiled
meanings retain the same local choice identity as relation-only evaluation.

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

This section and the later expansion analysis record the earlier explicit
executor. They are not current performance claims. The current execution flow,
remaining costs and downstream measurements are in
[possibility evaluation](possibility-evaluation.md#downstream-continuation-measurements-before-query-isolation-repair).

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
The cache improvements above are the lower-risk first step. The parent-search
cache described below is implemented; the other optimizations remain proposals.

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

The former private `_optimization/_packing.py` path and its numeric shared
compiler have now been removed. Packing tests compare the new relation-only
representation with explicit combinations; numeric meanings and world evidence
are still checked. The PR remains a draft pending broader integration
validation and the remaining model work, not because retaining more possibilities
is itself a defect.


## Parent-search cache and expansion cost

The update executor now reuses parent-search results for identical owned-axis
sets during one observation. The vocabulary and excluded introduced IDs are
fixed for that cache's lifetime. The cache lives in `_optimization`; the
uncached semantic rule is unchanged. Tests compare candidate sets and the full
world patches and weights for a two-input learning sequence. After this change,
the unit subset passes 454 tests; the full run still stops on the same four
closed-vocabulary integration assertions. Ruff and boundary checks pass.

A fresh three-run before/after comparison on this container measured:

| Case | Before cache | After cache |
| --- | ---: | ---: |
| `red cup is light` | 0.108 s | 0.092 s |
| Three-input learning/reuse case | 1.258 s | 0.894 s |

These are paired measurements, not directly comparable to the earlier timing
session. World counts and weights remain unchanged. The transfer case still
exceeds its 20-second measurement budget on the second statement.

There is no single polynomial bound in input length for the current explicit
representation. Relevant costs are:

- For `n` tokens, the chart has `O(n^2)` spans and `O(n^3)` span/split triples.
  If `A(i,j)` is the number of stored formations for span `(i,j)`, joins visit
  candidate pairs roughly proportional to
  `sum(i<k<j) A(i,k) * A(k,j)`, multiplied by slot checking and binding cost.
  Shape indexing reduces the pairs visited. The `A` values are not constants:
  distinct complete interpretations are stored explicitly, and can grow
  exponentially. Calling the whole algorithm simply cubic would be incorrect.
- There can also be quadratically many new contiguous-span descriptions. Each
  introduction currently rebuilds and validates the growing semantic space and
  lexicon. This adds work beyond chart joining even when few parses survive.
- Let `B` be incoming worlds, `R` viable interpretations, `k` distinct operation
  targets, `C` possible existing referents per target, `m` newly inferred parent
  choices, `P` alternatives per such choice, and `A` operation outcomes. Under
  uniform bounds, one update can create `O(B * R * (C+1)^k * P^m * A)` children.
  The `+1` includes the new referent. Actual counts vary by world and interpretation;
  incompatibility checks remove some combinations. Reference search/comparison
  also costs work before the product is constructed.
- Each child then incurs semantic comparisons/evidence revision and copying of
  its inherited branch facts. With `H` retained facts/evidence per world, fully
  materialized world storage is roughly `O(B_next * H)`. `plans` buffers bindings,
  `updates` buffers children, and `Memory.advance` constructs full resulting
  patches. Switching one loop to a generator does not remove these consumers.
- Queries visit worlds and their eligible remembered subjects. Even a short
  query can therefore be expensive after a long sequence of observations.

With an independent binary choice at each of `t` steps, eager enumeration alone
creates `2^t` worlds. That is a representation cost, not evidence that the
alternatives are semantically wrong.

### Recommended replacement of eager expansion

1. Store the common prefix once and each world's subsequent changes as an
   immutable difference. Keep post-fork identity distinct. This removes repeated
   history copying but does not by itself reduce the number of evaluated worlds.
2. Keep independent choices as separate alternatives referenced by operations,
   rather than constructing their Cartesian product immediately. Retain the
   weight expression and the choices on which each calculation depends. When an
   operation depends on multiple choices, evaluate the relevant combinations
   together, preserving their correlations.
3. Apply the same sharing to overlapping formed concepts: retain alternatives
   in possibility-space records referencing concepts and let enclosing operations
   reference those records. Semantic concepts do not own possibilities. Do
   not expand a complete interpretation tree just to reuse a subexpression.
4. Materialize complete worlds only for the requested observations/results.
   An output limit can cap returned worlds, but cannot alone guarantee fast exact
   ranking or normalization. Such guarantees need reusable factorizations or
   valid score bounds; a generator or arbitrary beam cutoff is insufficient.

For twenty independent binary choices, the choice representation can retain
forty alternatives plus their operations instead of materializing over one
million combinations. If a later operation genuinely depends jointly on all
choices, exact evaluation may still require exponential work. No general
polynomial-time guarantee is claimed.

These are changes to storage and execution, not new meanings or probability
rules. Never combine facts from incompatible worlds. Share only immutable
prefixes and pure calculations with identical inputs. The existing explicit
executor should serve as the small-case correctness reference while its eager
representation is replaced, not as a second competing production model.
