# Possibility evaluation

Possibility storage and evaluation scheduling are independent of semantic
concepts, numeric operators and semantic comparison. The implementation shares
one execution lifecycle across text, incremental and direct core inputs.
Implementation limits are listed below.

## Relation and semantic evaluation

| Stage | Inputs | Work and output | Excluded work |
| --- | --- | --- | --- |
| Relation evaluation | Concept definitions, slots, operation definitions and world-local attribute ownership | Explore concept selections and connections; compute operand fitness and relation weights; retain unexecuted operations | Attribute-value arithmetic and semantic comparison with remembered concepts |
| Semantic evaluation | Selected combinations, retained operations and that world's memory | Execute required semantic operations; compare meanings; evaluate existing-concept lookup versus new-concept formation; compute meaning weights | Eager expansion of every retained combination |

Relation evaluation completes without calling semantic evaluation. Attribute
ownership follows from declarations and the attributes introduced or changed by
an operation. If ownership has alternatives, retain them separately. Do not
execute attribute-value arithmetic to choose between them. An implementation
unable to expose this ownership information must change its metadata/interface;
it must not introduce a fallback that runs semantic evaluation first.

For `unseen move to kitchen`, relation evaluation can retain a new empty concept,
the alternative introducing `location`, the connected slots and the pending
operation. Semantic evaluation later computes the location value and comparisons
with remembered concepts. No language-specific exception belongs in core.

Relation preparation and possibility search share a work budget. Semantic
evaluation has its own optional work budget. An optional total budget caps their
combined work in a call without imposing a fixed allocation between stages.
After preparation, search and semantic
evaluation alternate, visiting retained combinations on demand. Unevaluated alternatives
remain available; they are not false or assigned zero weight. A relation-only
ranking is an exploration order, not a guarantee of the final ranking.

## Weight factorization

Let $z$ identify one worldline: a compatible selection of concepts,
connections and operation outcomes. For the input currently being processed,
write its weight as

$$
W(z)=W_{\mathrm{prev}}(z)R(z)M(z),\qquad
R(z)=\prod_i a_i(z).
$$

- $W_{\mathrm{prev}}$ is the weight inherited from preceding inputs, not the
  weight of a neighboring concept in relational order. It may itself be deferred.
- $a_i$ is one distinct operand-selection factor. It includes the applicable
  existing/new concept or inferred-attribute allocation. The
  [operand-fitness and novelty equations](incremental-understanding.md#operand-fitness-and-novelty)
  document that allocation.
- $M$ contains the meaning-dependent factors. Relation evaluation determines
  $R$ without evaluating $M$. Semantic evaluation does not rewrite $R$.
  Both depend on the selected worldline; this is computational separation, not
  an assertion of statistical independence.

The current raw meaning-dependent factor can be written as

$$
M_{\mathrm{raw}}(z)=\left(\prod_j q_j(z)\right)
\exp\left(\sum_k c_k E_k(z)\right).
$$

Here $q_j$ weights selection of a remembered existing concept or formation of
a new one; it is not a bonus for referring. $E_k$ is a distinct semantic
comparison contribution and $c_k$ its input confidence. An empty product is
one. Reusing a subexpression does not count its factor twice.

### Nested relation choices

An enclosing relation treats an already formed operand as one local choice.
It inherits that operand's internal factors; it does not redistribute them over
all combinations inside the operand. A local choice is identified by its source
occurrence and definition, shape and immediate operand extents, not by the
selected descendants or the final computed meaning. A forwarding formation
without operations preserves the forwarded operand's choice.

For a selected inner possibility $x$ and a new relation $r$, use

$$
W(r(x))=W(x)\,a(r,x).
$$

The new factor $a$ evaluates this relation's operand requirements and allocates
only its local choices. Descendant combinations do not create additional entries
in that allocation's denominator. Actual attribute ownership still affects
fitness; enclosing relations can introduce their own inferred-attribute
alternatives. Local alternatives that differ in definition, shape or operand
partition remain distinct. Sharing an allocation key never merges their meanings,
worldlines or retained results.

Worked invariants, without novel or missing-attribute alternatives:

- Two equally fitting inner choices weigh $1/2$ each. Adding one or eight outer
  relations with no additional choice leaves each at $1/2$, not $1/2^{n+1}$.
- Two inner leaf choices and two distinct local operation choices yield four
  possibilities at $1/4$ each. Further unambiguous outer relations do not divide
  those weights again.
- A missing attribute at the outer relation still creates its existing/inferred
  alternatives. With the documented $1:20$ allocation, each $1/2$ inner
  possibility produces weights $1/42$ and $10/21$.

These values are specified independently of implementation and tested through
explicit relation evaluation, packed alternatives and compiled interpretations
in `tests/unit/test_nested_relation_weights.py`.

### Conditional outcome allocation

The raw weight expression does not replace conditional allocation. The current
executor distributes a plan's mass $U$ over its operation/parent outcomes
with raw log weights $\ell_h$:

$$
W_h=U\frac{\exp(\ell_h)}{\sum_g\exp(\ell_g)}.
$$

Such local denominators remain dependencies of the weight expression. They do
not require blocking the next input. For the evaluated outcomes $E_p(t)$ of a
plan $p$, retain its raw incoming log mass $u_p$ and update

$$
z_p(t)=\log\sum_{h\in E_p(t)}\exp(\ell_{p,h}),\qquad
 d_p(t)=u_p-z_p(t).
$$

An evaluated world retains its raw support $b_w$ and the allocation dependencies
along its own path. Its currently available log weight is

$$
\ell_w(t)=b_w+\sum_{p\in\operatorname{path}(w)}d_p(t).
$$

Later semantic operations use the raw support and carry these dependencies
forward. When a sibling outcome is evaluated, its denominator changes; the
world's meaning is not recomputed merely to change that denominator. On
publication, each offset is recorded in its generating input's evidence, so
later inheritance revisions preserve the same allocation. When exploration
finishes, this is the same complete conditional formula above.

While exploration is incomplete, these weights are **conditional on evaluated
outcomes**, not final normalized probabilities. Query allocation likewise
accumulates evaluated requests and remembered matches incrementally, retaining
the maximum-fit and existing/new allocation formulas within each interpretation. It
returns candidates before every request or remembered match has been visited.
Adding evaluated alternatives can revise weights and ranks. Pending alternatives
are retained; they are not rejected or assigned zero weight.

### Independent query interpretations

Each query interpretation retains its own requested attributes, description
outcomes and remembered-subject alternatives. Equal returned values do not merge
these alternatives. In particular, comparisons from another interpretation must
not enlarge an existing-subject denominator for this interpretation.

For one incoming world of weight $W$, let $a_r$ be interpretation $r$'s relation
and meaning weight, $J_r$ its number of read operations, and $T_{rj}$ the evaluated
description outcomes for read $j$. The existing division among read operations
is retained. Each numeric description outcome receives an equal share of that
read's mass. Among currently evaluated reads, define

$$
b_{rj}=\frac{a_r/J_r}{\sum_{(u,v)\in E}a_u/J_u}.
$$

For one description $t$, the existing selection formula computes existing mass
$e_t$ and missing mass $n_t$ from its strongest semantic contribution. With
remembered-subject contributions $s_{tk}$, each answer keeps weight

$$
W_{rjtk}=W\frac{b_{rj}}{|T_{rj}|}\,
 e_t\frac{\exp(s_{tk})}{\sum_h\exp(s_{th})},\qquad
W_{rjt,\mathrm{missing}}=W\frac{b_{rj}}{|T_{rj}|}\,n_t.
$$

A direct subject address needs no existing/new selection. With no matching
subjects the description returns a missing answer with its full share. All
normalization scopes above are local to the identified alternatives. Reading
more interpretations changes their overall shares, not another interpretation's
existing/missing odds. Several subjects returning the same value remain separate
answer candidates. Partial allocations remain explicitly incomplete.

The [current scoring rules](scoring.md#relative-weights) remain distinct from
this execution design. These factors are relative weights, not calibrated
probabilities.

## Deferred calculations

For computed relation factors indexed by $D$, retain

$$
W(z)=W_{\mathrm{prev}}(z)
\left(\prod_{i\in D}a_i(z)\right)
\left(\prod_{i\notin D}a_i(z)\right)M(z).
$$

The latter product and $M$ are expressions, not numeric defaults. At the end
of relation evaluation for a selected combination, its relation factors are
complete. Retaining unfinished exploration elsewhere does not make that
combination's relation evaluation dependent on semantic evaluation.

For $m=F(x,y)$, retain the operation and operand references instead of computing
$m$. Requesting its meaning or a comparison involving it evaluates the required
operations. The numeric operator $F$ is unchanged. Reading an already computed
value does not execute the operation again.

Independent choices $x,y$ can retain $W(x,y)=a(x)b(y)$ without enumerating
the Cartesian product. A joint comparison adds $M(x,y)$; evaluate it only for
requested combinations and retain its dependency on both choices. Do not split
a joint factor into independent scores. All choices and pending calculations
belong to possibility space, not to fields on semantic concepts.

## Normalization and completion

For all retained worldlines $\Omega$, exact normalization is

$$
P(z)=\frac{W(z)}{\sum_{z'\in\Omega}W(z')}.
$$

If only a subset $S$ has complete weights, the available normalized share is

$$
P(z\mid S)=\frac{W(z)}{\sum_{z'\in S}W(z')}.
$$

These expressions require a positive denominator. The second is explicitly a
share among evaluated candidates, not a global probability or input confidence.
Do not give a partially computed weight a final normalized share. Report multiple
candidates with evaluation completeness when a budget expires. Exact global
ranking/normalization is not promised by an output limit or by these budgets.

Share immutable pre-fork memory and identical pure calculations. Never merge
post-fork memories or add the weights of worlds because their results coincide.

## Implementation and API

`Engine.evaluate(text)` creates the core `Evaluation` over text sources.
`observe` and incremental text use that same evaluator. `run` accepts optional
relation, meaning and total time budgets. These limits do not change semantic
coefficients or supply default weights for uncomputed factors. Omitting a budget requests
complete evaluation; `Engine.infer` uses this same path without a budget.

```python
from slang_core.inference import EvaluationBudget
from slang_language import Engine, load_knowledge

engine = Engine(load_knowledge("datasets/spatial-world"))
task = engine.evaluate("red cup at kitchen")
result = task.run(EvaluationBudget(total_seconds=0.3), limit=5)
# This is an example budget, not a model constant or a calibrated default.
if not result.meaning_complete:
    result = task.run(EvaluationBudget(total_seconds=0.3), limit=5)
# Resume again when needed. close() explicitly abandons unfinished work.
task.close()
```

Each call receives a fresh allowance. Stage limits can be combined with the total
limit; the first exhausted applicable limit pauses execution. No duration is a
model constant or a required maximum.

`relation_complete` means the initial input preparation has finished: connections
are available for search. Ownership contexts are prepared only for selected
worlds, including the first input. Operand projections and factors are evaluated
on demand and can still be pending. Independent
operand choices retain separate factors. `readings` exposes meanings computed so
far in exploration order, not globally ranked or normalized worldline results.
`worlds` contains evaluated meaning outcomes in descending log-weight order;
`answers` contains evaluated query-world candidates. Both precede global
normalization and can carry provisional conditional allocations.
`verifications` contains completed proposition checks, paired with their readings
and weighted over the worlds checked so far. An uncomputed check produces no
entry, rather than a false result with zero support.
`weights_complete` distinguishes complete allocation from weights conditioned on
the evaluated subset. It does not certify the ranking of a still-running search.
`limit` restricts returned candidates, not exploration or retained
work. These are the best **evaluated** candidates, not certified global top-k.
`WorldCandidate.before`, `changes` and `support` preserve the selected world;
`facts` overlays the change on its own preceding facts. `heap` is a detached
address snapshot, so the result can still be inspected after cancellation or
later memory updates. Snapshot creation and sorting are output costs outside the
cooperative evaluation budgets.

`execution` is available after the input sequence finishes. Each evaluated world
can continue into a following input before sibling readings or numeric outcomes
finish. The following input uses that world's unpublished facts and weight
dependencies. Query and proposition checks start as their readings become
available. A question's candidate values can be returned while other question
readings, memory matches and preceding-input alternatives remain pending.

Partial statement outcomes are proposals. The existing query/verification
precedence remains unchanged. If a later reading makes an input a query,
statement continuations from that input become ineligible; their descendants
are also excluded. This does not merge memories or count an invalid path's
answers. After upstream interpretations finish, precedence is stable.

Punctuation closes a text source, not its exploration. Incremental `feed` and
`add` retain these sources. `Understanding.evaluate()` freezes the supplied
sources and exposes the same resumable evaluator; `finish()` runs it without a
budget. No sentence boundary forces exhaustive evaluation while feeding text.

No speculative memory is published. Finalized stages publish in input order
once exploration has finished. Cancellation releases unpublished allocations;
previously finalized publications remain. Only the selected path's facts are
passed to a continuation. Shared ownership calculations and address metadata
do not share post-fork observations.

`relation_complete` reports completion of the initial relation preparation,
not exhaustion of possibility search. `meaning_complete` reports completion of
the observation, including search and publication.

Time limits are cooperative. Checks occur between chart joins, operand projections,
fitness calculations, semantic alternatives, memory plans/outcomes, query matches
and proposition checks.
One work unit can overrun a deadline. Pending work remains in the task; closing
it releases temporary allocations. Do not modify its memory externally and then
resume it: a revision/fact check rejects stale execution.

| Area | Implemented | Remaining scope |
| --- | --- | --- |
| Relation/meaning boundary | Prepare ownership and parent metadata in selected worlds on demand; share identical relation calculations without enumerating all ownership or value combinations first | Many distinct parent/ownership alternatives still require distinct work |
| Relational alternatives | Closed lexical and composed alternatives are shared; projections and operand factors are computed on demand with resumable work boundaries; combinations are selected on demand | Open structures are not all packed; an exact operand allocation still inspects all candidates in that comparison, so distinct descriptions and genuinely joint predicates can require many local combinations |
| Meaning computation | Stream each evaluated operation/parent outcome and query match; carry deferred allocation denominators to later inputs | Exact final normalization still needs all contributing alternatives, but no longer blocks a provisional result or a following input |
| Memory storage | Independent published changes remain separate; unpublished worlds use persistent parent/difference records and can feed later inputs | Exhaustive publication and retained evaluated worlds still have a storage cost |
| Budgets and results | Resumable total and stage budgets, partial world/answer results, output limit, detached result addresses and cancellation cleanup | No global top-k guarantee or global probability before exhaustive completion |

The search orders unvisited formations by their largest operand extent, then by
the number of declared operand requirements. These are structural estimates of
work, not meaning scores. It discovers one additional root per result rather
than allocating every root before returning the first result. The available
relation frontier is ordered by its computed weights. Unvisited combinations
are not asserted to be lower. Identical ownership calculations may
be reused across different values with the same owned fields and parent choices; their worldlines, facts and weights are
never merged. `ReadingSource` prepares direct core input before execution;
`FormationSource` prepares connected input. Both produce `PreparedInterpretation`.
A source can be rebound to one world's ownership context; identical context
calculations are shared without combining facts. Update and answer processing
consume this contract without calling relation preparation again. The execution
scheduler interleaves input positions and prefers the strongest currently
evaluated incoming world within each position. Pending initial memory-world
enumeration has its own scheduling group, so it cannot block the first world.
Provisional denominators can lower priorities as more outcomes are evaluated;
the queue refreshes them before choosing work. This ordering is isolated behind
`EvaluationSchedule` and does not enter semantic formulas. Shared sources replay
prepared interpretations, not the work markers already consumed to produce them.

An operand comparison is identified by the operation occurrence, operand extent
and required attributes. The store first indexes these requests without
projecting their candidates. When search needs a comparison, it projects that
operation/operand scope and applies the unchanged maximum-fitness and allocation
formulas. Pausing preserves the unfinished allocation; it never substitutes a
partial maximum or denominator. This reduces work before useful results but
does not remove the worst-case cost of exhaustively evaluating a large scope.

## Verification

Measure returned candidate quality over elapsed time and time to plausible top
answers. Low-ranked alternatives may remain unexplored; exhaustive completion
and equality of the complete candidate set are not the performance criterion.
Include input preparation, relation search, semantic evaluation, result retrieval
and rendering. Relation-only candidates and empty statement changes do not count
as answers. Record missing answers, unknown leaders and later rank reversals.

For example, compare the same input in sequential fresh processes:

```sh
uv run python apps/evaluation/src/evals/bench_answer_latency.py \
  --baseline /path/to/baseline \
  --text 'unseen move to kitchen. unseen is red. unseen where?' \
  --expected kitchen --seconds 0.1 0.3 1 2 5 --repeats 5
```

The benchmark resumes with short total allowances and records the actual time
each ranked result is returned. Snapshots returned after a checkpoint do not
count as available at that checkpoint. Vocabulary loading and optional initial
facts are outside the timer. Initial facts use JSON worlds of `[subject, axis,
value]` rows supplied with `--facts`; state this fixture when reporting results.
Neither the expected answer nor the reporting checkpoints affect search order.
The default polling interval is 10 ms; measured
latency includes polling and snapshot costs, and a work unit may overrun it.

Report both the first appearance of the expected top answer and when it becomes
top and stays there for the rest of the observed run. The latter is retrospective
benchmark evidence, not a production stopping condition or a global guarantee.
Also inspect the returned candidate contents and weights. A later rank reversal
must not be hidden by reporting only first appearance. An unknown response or
zero returned answers is not a successful speedup. Candidate multiplicity is
preserved; worlds with equal answers never pool their weights.

Both revisions must support the same budget interface. For revisions before
`total_seconds`, apply only the shared deadline plumbing to an isolated baseline
checkout and disclose that instrumentation. Preserve its exploration and scoring
rules. Separate small exhaustive comparisons still verify that implementation
changes preserve results and weights; that correctness check is not a prerequisite
for returning a useful partial result at runtime.

Tests compare packed versus explicit relational combinations, resumed versus
unlimited execution (including weights and memory), and independent changes
versus explicitly enumerated small worlds. Twenty independent binary operands
produce forty local factor entries. A single operand containing twenty independent
binary role choices can be projected without expanding their million combinations;
three selections can then be retrieved without exhausting the rest. Twenty
independent binary memory changes
can be retained without materializing a world. A test replaces semantic arithmetic
and comparison entry points with failures during relation preparation.

Run `uv run python apps/evaluation/src/evals/bench_possibilities.py` to measure
retained chart structures, relation preparation and time to the first semantic
result. This does not measure exhaustive memory publication.

Run `uv run python apps/evaluation/src/evals/bench_budgeted.py` for bounded timing.
The script reports incomplete exploration explicitly and closes unfinished work.
Run `uv run python apps/evaluation/src/evals/bench_relation_search.py --repeats 5`
to measure preparation, deadline overrun and retrieval of the exhaustive top-five
relations, including ties, under the same time budgets. Results completed after
the deadline do not count toward retrieval. Each trial starts after garbage
collection; vocabulary loading and task construction are outside the timer,
while chart construction is inside it. This checks relation ranking, not final
semantic correctness. In particular, an artificial repeated-word input can rank
a whole-input new concept highest. Compare complete relation sets and weights
as well as budgeted retrieval when changing search order.
The downstream tests also delay a preceding reading while returning a following
answer or proposition check, retract descendants when query precedence changes,
compare serial and pipelined allocations, and return a query after fewer than
32 outcomes from a plan with $2^{20}$ numeric combinations. An initial memory
with $2^{20}$ independent worlds likewise returns an answer without enumerating
that product, including alternatives with different attribute ownership. Run
the full suite as well as focused
stage-boundary, world-isolation and cancellation tests when changing execution.

### Downstream continuation measurements (before query-isolation repair)

The downstream implementation was compared with commit `404e53f`, using three
sequential fresh-process trials per revision, `PYTHONHASHSEED=0`, a 10 ms polling
interval and five returned candidates. Vocabulary loading was excluded. All
input preparation, relation and meaning work, retrieval and rendering were
included. The table reports the median time until the expected answer led and
stayed ahead for the rest of the observed run, not time to enumerate all answers.

| Input | Dataset | Expected answer | Before | After |
| --- | --- | --- | ---: | ---: |
| `ball move from a to b. ball move from b to c. ball where?` | `minimal-world` | `c` | 0.578 s | 0.074 s |
| `unseen move to kitchen. unseen is red. unseen where?` | `spatial-world` | `kitchen` | 0.564 s | 0.347 s |

Both cases completed within the three-second observation ceiling. Exhaustive
completion became slower: respectively 0.590 to 1.085 s and 0.627 to 1.108 s.
These measurements support earlier useful answers, not a reduction in total
exhaustive work or a runtime guarantee that the leading answer will remain first.

An artificial ambiguity case used
`light light light light light light light light cup where?`, with one initial
world containing `cup.location=kitchen`, `cup.color_value=red` and
`cup.weight=light_weight`. Before the change no answer was returned within five
seconds. Afterward `kitchen` first led at a median 0.873 s, but an unknown answer
subsequently overtook it. Neither revision reached a retained expected leader
within that ceiling. Removing the completion barrier therefore improves access
to evaluated candidates without yet establishing equivalent early-answer quality
for this stress case.

### Query-isolation repair

The later query repair removes cross-interpretation allocation and answer-value
max pooling. This intentionally changes the historical query results above;
complete equivalence with that implementation is no longer the target.

Three five-second trials of the same repeated-light query retained an unknown
leader after the repair. In a diagnostic run, the leading interpretation treats
all eight occurrences of `light` plus `cup` as one new concept. Its raw read
log weight is -9.281 and its strongest remembered match contributes 0.0002.
The strongest evaluated read with contribution 1 has raw log weight -13.809.
These are independent interpretations. The old implementation incorrectly let
the latter's match strength affect the former's allocation.

The repaired diagnostic returned an unknown candidate with weight 0.921 and a
separate `kitchen` candidate with weight 0.049; additional `kitchen` candidates
from other interpretations remain separate. These are provisional weights, not
calibrated confidence. This verifies removal of the allocation defect, not an
improvement in the stress case's leading answer. Exploration and interpretation
weights require separate investigation; no compensating coefficient was added.
