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
evaluation has its own work budget. After preparation, search and semantic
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

This raw expression does not replace conditional allocation. The current
executor distributes a plan's mass $U$ over its operation/parent outcomes
with raw log weights $\ell_h$:

$$
W_h=U\frac{\exp(\ell_h)}{\sum_g\exp(\ell_g)}.
$$

Such local denominators remain dependencies of the weight expression; they
cannot be omitted merely because evaluation becomes lazy. The [current scoring
rules](scoring.md#relative-weights) remain distinct from this execution design.
These factors are relative weights, not calibrated probabilities.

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
`observe` and incremental text use that same evaluator. `run` accepts separate
relation and meaning time budgets. Neither budget changes a semantic coefficient
or supplies a default weight for an uncomputed factor. Omitting a budget requests
complete evaluation; `Engine.infer` uses this same path without a budget.

```python
from slang_core.inference import EvaluationBudget
from slang_language import Engine, load_knowledge

engine = Engine(load_knowledge("datasets/spatial-world"))
task = engine.evaluate("red cup at kitchen")
result = task.run(EvaluationBudget(relation_seconds=0.1, meaning_seconds=0.1), limit=5)
# This is an example budget, not a model constant or a calibrated default.
if not result.meaning_complete:
    result = task.run(EvaluationBudget(relation_seconds=0.1, meaning_seconds=0.1), limit=5)
# Resume again when needed. close() explicitly abandons unfinished work.
task.close()
```

`relation_complete` means the initial input preparation has finished: connections
and world-local ownership contexts are available for search. Operand projections
and factors are evaluated on demand and can still be pending. Independent
operand choices retain separate factors. `readings` exposes meanings computed so
far in exploration order, not globally ranked or normalized worldline results.
`worlds` contains completed meaning outcomes in descending raw log-weight order;
`answers` contains completed query-world candidates, also before global
normalization. `limit` restricts returned candidates, not exploration or retained
work. These are the best **evaluated** candidates, not certified global top-k.
`WorldCandidate.before`, `changes` and `support` preserve the selected world;
`facts` overlays the change on its own preceding facts. `heap` is a detached
address snapshot, so the result can still be inspected after cancellation or
later memory updates. Snapshot creation and sorting are output costs outside the
cooperative evaluation budgets.

`execution` is available only when that observation's execution is complete.
Partial statement outcomes are proposals. Query/verification precedence is
settled after all readings are known. If a query takes precedence,
statement proposals are discarded without publishing them. Query allocation
requires its competing readings before evaluating each memory world; the
computed answer worlds can then be returned before all memory worlds finish.
No partial statement is published. Punctuation separates observations; preceding
complete observations can be published while a following observation is pending.

`relation_complete` reports completion of the initial relation preparation,
not exhaustion of possibility search. `meaning_complete` reports completion of
the observation, including search and publication.

Time limits are cooperative. Checks occur between chart joins, operand projections,
fitness calculations, semantic alternatives, memory plans/outcomes and query worlds.
One work unit can overrun a deadline. Pending work remains in the task; closing
it releases temporary allocations. Do not modify its memory externally and then
resume it: a revision/fact check rejects stale execution.

| Area | Implemented | Remaining scope |
| --- | --- | --- |
| Relation/meaning boundary | Project only relevant ownership and parent metadata directly from stored layers; retain correlated ownership alternatives without the value-world product | Many distinct parent/ownership alternatives still require distinct work |
| Relational alternatives | Closed lexical and composed alternatives are shared; projections and operand factors are computed on demand with resumable work boundaries; combinations are selected on demand | Open structures are not all packed; an exact operand allocation still inspects all candidates in that comparison, so distinct descriptions and genuinely joint predicates can require many local combinations |
| Meaning computation | Compile a selected reading and evaluate its memory/operation outcomes before requesting the next reading; return complete raw-weight outcomes while other readings remain pending | A plan's conditional allocation still needs all of that plan's numeric/parent outcomes; query allocation needs its competing readings |
| Memory storage | Independent published changes are retained as layers; selected worlds use persistent parent/difference records; equal worlds stay distinct | Inference still collects children for exact conditional allocation and final publication |
| Budgets and results | Separate resumable stage budgets, partial world/answer results, output limit, detached result addresses and cancellation cleanup | No global top-k guarantee or global probability before exhaustive completion |

The search orders unvisited formations by their largest operand extent, then by
the number of declared operand requirements. These are structural estimates of
work, not meaning scores. It discovers one additional root per result rather
than allocating every root before returning the first result. The available
relation frontier is ordered by its computed weights. Unvisited combinations
are not asserted to be lower. Identical ownership calculations may
be reused across different values with the same owned fields and parent choices; their worldlines, facts and weights are
never merged. `ReadingSource` prepares direct core input before execution;
`FormationSource` prepares connected input. Both produce `PreparedInterpretation`.
Update and answer processing consume this contract without calling relation
preparation again.

An operand comparison is identified by the operation occurrence, operand extent
and required attributes. The store first indexes these requests without
projecting their candidates. When search needs a comparison, it projects that
operation/operand scope and applies the unchanged maximum-fitness and allocation
formulas. Pausing preserves the unfinished allocation; it never substitutes a
partial maximum or denominator. This reduces work before useful results but
does not remove the worst-case cost of exhaustively evaluating a large scope.

## Verification

Measure user-visible speed as time to the same completed response. Include input
preparation, relation search, semantic evaluation, memory publication, query
evaluation and rendering. Verify the final response and the complete answer
candidate multiset and weights before reporting a latency reduction. Preparation
time, deadline overrun and time to a relation candidate are separate diagnostic
metrics; none establishes how quickly an answer of equal quality is available.

For example, run the same complete response against the current checkout and an
older checkout, in sequential fresh processes:

```sh
uv run python apps/evaluation/src/evals/bench_answer_latency.py \
  --baseline /path/to/baseline \
  --text 'unseen move to kitchen. unseen is red. unseen where?' \
  --repeats 5 --timeout 20
```

Vocabulary loading is outside the timer. Candidate multiplicity is preserved;
weights must agree within an absolute log-weight tolerance of 1e-12. A timeout
reports an unfinished measurement, not a low-quality answer or a speedup. An
unchanged unknown response does not establish successful interpretation. State
the actual input and response when reporting results.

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
Run the full suite as well as focused stage-boundary, world-isolation and
cancellation tests when changing execution.
