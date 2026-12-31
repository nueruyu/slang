# Possibility evaluation: agreed execution design

Status: **agreed design, not yet implemented**. The current eager executor and
its measurements are described in [incremental understanding](incremental-understanding.md).
This change concerns possibility storage and evaluation scheduling. It does not
change semantic concepts, the four semantic operators, or semantic comparison.
Use the [terminology](terminology.md) consistently in discussions and code.

## Two evaluation stages

| Stage | Inputs | Work and output | Excluded work |
| --- | --- | --- | --- |
| Relation evaluation | Concept definitions, slots, operation definitions and world-local attribute ownership | Explore concept selections and connections; compute operand fitness and relation weights; retain unexecuted operations | Attribute-value arithmetic and semantic comparison with remembered concepts |
| Meaning evaluation | Selected combinations, retained operations and that world's memory | Execute required semantic operations; compare meanings; evaluate existing-concept lookup versus new-concept formation; compute meaning weights | Eager expansion of every retained combination |

Relation evaluation completes without calling meaning evaluation. Attribute
ownership follows from declarations and the attributes introduced or changed by
an operation. If ownership has alternatives, retain them separately. Do not
execute attribute-value arithmetic to choose between them. An implementation
unable to expose this ownership information must change its metadata/interface;
it must not introduce a fallback that runs meaning evaluation first.

For `unseen move to kitchen`, relation evaluation can retain a new empty concept,
the alternative introducing `location`, the connected slots and the pending
operation. Meaning evaluation later computes the location value and comparisons
with remembered concepts. No language-specific exception belongs in core.

Relation exploration has a work budget. Meaning evaluation then has its own
work budget and visits promising retained combinations. Unevaluated alternatives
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
  existing/new concept or inferred-attribute allocation. The current experimental
  [operand-fitness and novelty equations](incremental-understanding.md#operand-fitness-and-novelty)
  document that allocation; their provisional parts remain provisional.
- $M$ contains the meaning-dependent factors. Relation evaluation determines
  $R$ without evaluating $M$. Meaning evaluation does not rewrite $R$.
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
The schematic factorization is not a new independently calibrated probability
model or permission to preserve implementation defects.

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
combination's relation evaluation dependent on meaning evaluation.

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
