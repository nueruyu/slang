# Basic semantic operations

The core evaluates the same expressions for concept formation and field
updates. A coordinate is one finite real number within one possibility.
Absent coordinates supply zero to arithmetic. Values are not probabilities
and are not clipped. Declaring an unset attribute remains distinct from
omitting that attribute; [comparison](scoring.md) handles this distinction.

## Coordinate equations

For coordinate values $a,b$:

$$
\operatorname{intersect}(a,b)=\operatorname{median}(a,b,0),\qquad
\operatorname{add}(a,b)=a+b,\qquad
\operatorname{multiply}(a,b)=ab.
$$

For all operands $x_1,\ldots,x_n$ of a connected UNION expression, let
$P=\{x_i\mid x_i>0\}$ and $N=\{x_i\mid x_i<0\}$. Its possible results are

$$
\operatorname{union}(x_1,\ldots,x_n)=
\{\max P\mid P\ne\varnothing\}\;\cup\;
\{\min N\mid N\ne\varnothing\}.
$$

If both sets are empty, the result is zero. If both are nonempty, the
operation forks into two possibilities. This set describes available
values, not a rule for merging paths with equal results.

INTERSECT retains the smaller magnitude when signs agree, and zero when
they differ. UNION retains the stronger magnitude in each direction.
ADD can cross zero; MULTIPLY by -1 reverses the selected coordinates.
The enclosing field and unrelated attributes are unchanged.

Scalars broadcast over the union of coordinates supplied by vector operands.
A scalar does not invent coordinates when every vector operand is empty.
Coordinates fork independently; their combinations form complete results.
A previously computed intermediate result is shared within its possibility,
so using it twice does not choose two different outcomes for it.

## Grouping and subsequent operations

Both groupings below produce the same two results:

$$
\operatorname{union}(0.5,\operatorname{union}(1,-1))
=\operatorname{union}(\operatorname{union}(0.5,1),-1)
\longrightarrow\{1,-1\}.
$$

In the negative alternative, the positive 0.5 contributes zero. A connected
UNION expression is evaluated as a whole; it does not create a third 0.5
alternative. INTERSECT, ADD and MULTIPLY are associative over real numbers
(up to floating-point roundoff). Mixed operators retain their written order.

$$
\operatorname{add}(\operatorname{union}(1,-1),2)
\longrightarrow\{3,1\}.
$$

The negative alternative may become positive in the subsequent ADD.
No persistent sign restriction is installed by UNION. If separate paths
later reach the same value, they remain distinct possibilities.

For a reused intermediate result, let $f(x)=2+\operatorname{union}(x,-x)$.
Then $f(1)$ produces 1 or 3, and $f(f(1))$ has four paths with results
-1, 1, 3 and 5. The two occurrences of the argument in $f$ use the same
selected argument value.

## Data and execution

[Slot expressions](dataset.md#slot-expressions) select operands and combine
these four operators. `current` and `input` operate on a field's coordinates;
`left` and `right` operate on the meanings of its referenced values. Both
use this evaluator after operand preparation. The output is stored directly as
numeric coordinates; it is not converted into another expression for later
replay. Static and formed concepts share the same attribute representation and
inheritance resolver. Field coefficients survive storage and resolution.
A list of addresses is merely a compact representation of coefficients 1.

For example, a field containing `red: 1` becomes `red: 0.5` after
`multiply(current, 0.5)`, `red: 2.5` after adding `2 * input(red)`, and
`red: -2.5` after multiplication by -1. Reading it for another computation
must retain these magnitudes. Positive-answer selection is a separate read
operation and does not alter stored coordinates.

Expression results do not assign weights to possibilities. The existing
[world-weight rules](scoring.md#world-weights) apply to each surviving path.
