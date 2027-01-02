# Possibility evaluation

A worldline is one compatible interpretation and its own memory. Competing
worldlines remain separate, even when they currently produce the same answer.
The [conceptual model](conceptual-model.md) defines these objects;
[scoring](scoring.md) defines semantic comparison.

## Relation and semantic evaluation

| Stage | Evaluates | Does not evaluate |
| --- | --- | --- |
| Relation evaluation | Connections, operand requirements and attribute ownership in the selected world | Attribute values or similarity to remembered meanings |
| Semantic evaluation | Operation results, remembered concepts and branch-local facts | Every possible combination in advance |

An operand can own an attribute without having a known value for it. Ownership
may follow from a definition, memory or a retained attribute-inference
alternative. Relation evaluation needs that ownership information, not the
result of numeric semantic operations.

For example, `unseen move to kitchen` can retain an empty new concept and an
alternative that introduces its location attribute. Computing a location value
and comparing the concept with memory happen during semantic evaluation.

## Weight factorization

For a worldline $z$, let $W_{\mathrm{prev}}(z)$ be its weight from preceding
inputs. Its next weight is

$$
W(z)=W_{\mathrm{prev}}(z)R(z)M(z),\qquad
R(z)=\prod_i a_i(z).
$$

Each $a_i$ is introduced by a concept recognition or by new contextual evidence
from an operand requirement. Recognition without an outer connection also
contributes a factor. Shared inner factors are carried once. $M$ contains
meaning-dependent factors. Semantic evaluation does not recalculate $R$.
Both stages concern the same worldline; separating the computations does not
make their choices independent.

### Concept recognition

Concept recognition retains existing and new interpretations of the same input
extent. Connections provide contextual evidence; they are not a prerequisite
for recognizing a concept. An atomic concept and a compound formed by existing
operations participate in the same recognition rule. A compound is not a new,
uninterpreted concept merely because it was formed during this input.

Operand evaluation reports attribute ownership only. It neither chooses between
existing and new concepts nor introduces alternatives. Concept recognition uses
that evidence, retains attribute-inference alternatives when needed, and assigns
the existing/new factors below. Already evaluated inner factors are carried once.

Without surrounding connections, a known atomic interpretation fits with score
one. A new interpretation of the same extent consequently has factor 0.05.
For a compound, its declared internal connections supply the evidence. If no
existing interpretation fits, the new factor is one. Candidate count does not
change either raw factor. Independent worlds supply their own ownership facts.

Prediction: `cup is red` interpreted through known concepts outranks an
uninterpreted new concept covering the same input, including when neither has
an outer slot. Counterexample: when the existing interpretation lacks a required
attribute, the new interpretation remains eligible with factor one. No rule
depends on these words, sentence position, or the expected answer.

Let $s_i\in[0,1]$ be the fitness of an existing concept interpretation in its
context and $b$ the novelty floor.
Ownership currently gives binary fitness: one when all required attributes
exist, zero otherwise. An empty requirement is satisfied.

An existing compound supplies the product of its internal requirement fitness
and the factors of its distinct inner new-concept recognitions. Requirements
satisfied through one of those new recognitions are accounted for there, once.
Surrounding requirements add evidence about the compound's output attributes.
Inferred attributes are not retroactively used to claim that an existing
interpretation already fit before inference. In particular, a missing existing
field supplies fitness zero, not its floor-adjusted weight 0.05.

$$
e_i=b+(1-b)s_i,\qquad
n=b+(1-b)(1-\max_i s_i).
$$

With no existing candidate, the maximum is zero. A newly evaluated requirement
of an existing interpretation uses its own $e_i$. A compound carries its inner
factors rather than applying a second existing factor to their product.
New concepts and inferred attributes each use $n$, evaluated
before the required attributes are added. The current default is $b=0.05$;
it is an experimental parameter, not a calibrated probability.

These are raw factors. Neither side is divided by its number of candidates.
The rule applies both inside a connection and without an outer connection.
There is no additional penalty for occupying the outermost position.

### Nested relation choices

When relation $r$ uses an already formed concept $x$,

$$
W(r(x))=W(x)a(r,x).
$$

The internal factors of $x$ are carried once. Adding a fitting relation supplies
factor one. It does not redistribute the inner alternatives.

| Example | Raw weights |
| --- | --- |
| Two equally fitting inner alternatives | One each |
| The same alternatives with eight additional fitting relations | Still one each |
| Two inner alternatives and two fitting outer alternatives | Four separate worlds, each with weight one |
| A missing attribute, with no fitting existing alternative | Existing factor 0.05; inferred-attribute factor one |

The final normalized shares depend on all evaluated worlds. For example, two
worlds of weight one have shares one half. That division belongs to result
normalization, not to each relation inside them.

### Semantic outcomes and questions

An operation may produce multiple values, and a new concept may have multiple
parent hypotheses. Each outcome retains its evaluated weight. A single outcome
also retains its evaluated weight; it is not rescaled to the incoming weight.
The numeric operators themselves add no probability factor.

Questions use the same existing/new concept factors as writes. Each
interpretation, description outcome and remembered match remains separate.
Reading multiple attributes does not divide an interpretation's weight by the
number of attributes. A new-concept alternative means an unanswered request;
asking a question does not create a remembered subject.

The [semantic weighting section](scoring.md#world-weights) combines concept
selection, input-premise evidence and explicit comparisons. Concept selection
and premise evidence have distinct purposes and weight transformations.

## Deferred calculations

Store alternatives with their dependencies. Select compatible combinations on
demand. A computed outcome may feed the next input before sibling outcomes have
been explored. An unevaluated alternative is pending, not false.

Semantic operation results can be shared when the operations and operands are
the same. Memory comparisons also depend on the selected world's facts and
inheritance. Reusing a calculation never merges those worlds or their weights.

A new-concept factor depends on the best eligible existing fit. The current
implementation finishes that comparison scope before emitting its factor.
It does not need to finish unrelated comparisons or every complete worldline.
Reaching the maximum fitness of one completes that comparison immediately.
Individual existing-match factors may be returned while the maximum is pending.
The unanswered alternative waits for the maximum, including on the query path.
Other interpretations can advance while a comparison remains pending; no
unfinished factor is used as though it were final.

## Normalization and completion

For evaluated world alternatives $S$,

$$
P_S(z)=\frac{W(z)}{\sum_{u\in S}W(u)}.
$$

This is a relative share within $S$. It is not calibrated confidence, and it is
not final while other alternatives remain unexplored. More alternatives can
change the denominator without changing a previously computed raw weight.
A later change to the world's evidence can change that weight itself.

Equal answers do not pool weights. A leading unknown or tied leaders with
different answers leave a single-answer request unresolved. Verification checks
the complete requested proposition within each world.

## Search and budgets

Relation and semantic evaluation can have separate time budgets. A total budget
can limit both. A step budget can also cap the number of resumable advances across
input preparation, relation evaluation and semantic evaluation. Each advance,
including the check that discovers completion, consumes one step. This is an
execution limit, not a count of worldlines or a probability factor. A step may
still contain a local scan, so equal step budgets need not take equal wall time.
Exhausting a budget is normal request completion. Return the candidates already
evaluated and retain the evaluated statement worlds for following inputs, keeping
their facts separate. Exploration need not be exhaustive for a result to be
usable. Judge a bounded result by its contents, not by whether work remains.
No evaluated candidate means no answer; it does not justify inventing one.
An explicitly marked language question with no evaluated answer is unanswered,
even if an expression interpretation has already completed. This does not
reclassify that expression or retract another interpretation's published facts.

An explicitly resumable request may instead pause at the same boundary and keep
pending work. Each resumption supplies a new budget; consumed steps are reported
cumulatively. Time and step limits apply together. Exhaustiveness is diagnostic
information, not a success condition.

Work resumes from retained state. An output limit restricts what
is returned; it does not discard unreturned alternatives or guarantee that the
best possible world has already been found.

Search order and weight calculation are separate responsibilities. A scheduling
heuristic can choose which candidate to evaluate next, but cannot change its
weight to make it earlier or later. Performance measurements must report when a
plausible leading answer becomes available, not just whether execution stopped
within a timeout.

Ordinary, incremental and budgeted text input must use the same semantic
feedback path. After an observed prefix supplies a computable meaning, its
existing factors prioritize extensions of that prefix. Later evidence can
change that order. Pending operands do not invent values, competing meanings
remain retained, and priority calculations never become additional weight
factors. A production test must exercise the ordinary language API; an
evaluation-only engine does not establish this contract.

Text search extends evaluated prefixes using their semantic weights. A deferred
search retains alternatives not reached by those extensions. Neither ordering
guarantees that the globally strongest candidate is visited early. Local
projection and genuinely joint constraints can still require many combinations.

## Verification

Specification-derived tests cover:

- raw factors independent of candidate count;
- nested fitting relations without repeated penalties;
- inferred attributes remaining possible;
- separate operation outcomes and parent hypotheses retaining their weights;
- identical rules for explicit, packed and compiled interpretations;
- partial results and following inputs before exhaustive completion;
- branch-local memory and independent answers.

See [incremental understanding](incremental-understanding.md) for experiment
cases and [development](development.md) for API usage. Test success does not
establish good rankings on every ambiguous input.

## Interpretation isolation during execution

A result kind belongs to one interpretation. Discovering a question or a
verification does not retract a different interpretation's memory or answer.
Each interpretation continues with its own resulting memory; a read preserves
that memory. Final answer selection inspects evaluated answer candidates only.
An unrelated verification cannot veto an answer.

Search combines each preceding world's log weight with the latest evaluated
current-input contribution. A shared input calculation excludes the incoming
weight, even when several independent worlds have identical facts.

Let \(\ell_{t-1}(w)\) be the preceding world's log weight and
\(d_t(w)\) the evaluated contribution of the current input. Scheduling uses

\[
\pi_t(w) = \ell_{t-1}(w) + d_t(w).
\]

Before feedback exists, the scheduler uses the preceding weight alone. This is
an exploration order, not another factor added to final support. Cached input
contributions may be reused for equal facts; incoming world weights remain
separate. Prefix inspection can still display the combined world weight.

## Retained prefix alternatives

At each observation, evaluated but unselected readings remain available alongside
extensions of the selected reading. The next evaluated reading is selected by
its existing weight, not by the order of lexical definitions. If later evidence
lowers a leading reading below a retained alternative, exploration can continue
from that alternative's previously evaluated state. Incomplete meaning alone
is not a negative factor.

For a reading \(h\), let \(J_t(h)\) contain its distinct evaluated factors after
observation \(t\). Search compares

\[
W_t(h)=W_{\mathrm{previous}}(h)\prod_{j\in J_t(h)}f_j(h),\qquad
h^*=\arg\max_{h\in H_t}W_t(h).
\]

Here \(H_t\) includes offered continuations of retained readings. Updating a
factor replaces its previous value; exploration never multiplies a preview
weight into final support. Unevaluated alternatives are still available, so this
local ordering does not claim a global optimum over undiscovered readings.

Prediction: an initially lower-weight reading can lead after the next input,
without deleting the former leader or changing either reading's final factors.
Counterexample: keeping only the emitted leader before the next observation
loses that behavior even if the priority queue itself sorts correctly.
