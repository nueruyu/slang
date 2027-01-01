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

Each $a_i$ is a factor for one distinct relation. $M$ contains meaning-dependent
factors. Semantic evaluation does not recalculate $R$. Both stages concern the
same worldline; separating the computations does not make their choices
independent.

### Operand fitness and novelty

Let $s_i\in[0,1]$ be an existing operand's fitness and $b$ the novelty floor.
Ownership currently gives binary fitness: one when all required attributes
exist, zero otherwise. An empty requirement is satisfied.

$$
e_i=b+(1-b)s_i,\qquad
n=b+(1-b)(1-\max_i s_i).
$$

With no existing candidate, the maximum is zero. Existing alternatives use
their own $e_i$. New concepts and inferred attributes each use $n$, evaluated
before the required attributes are added. The current default is $b=0.05$;
it is an experimental parameter, not a calibrated probability.

These are raw factors. Neither side is divided by its number of candidates.
A new alternative does not receive an additional penalty merely because it
occupies the outermost position.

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
can limit both. Work resumes from retained state. An output limit restricts what
is returned; it does not discard unreturned alternatives or guarantee that the
best possible world has already been found.

Search order and weight calculation are separate responsibilities. A scheduling
heuristic can choose which candidate to evaluate next, but cannot change its
weight to make it earlier or later. Performance measurements must report when a
plausible leading answer becomes available, not just whether execution stopped
within a timeout.

The current search orders unevaluated connections by operand span and request
count, then ranks its evaluated frontier by relation weight. It does not yet
guarantee that the globally strongest candidate is visited early. Local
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
