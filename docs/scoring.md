# Scoring

Scores compare interpretations that can execute. A high score cannot
repair a missing required operand or authorize an incompatible update.

## Semantic comparisons

Each direct label contributes one sparse coordinate of strength 1.
Imported weighted vectors retain their strengths. Projection follows
positive parent links and averages contributions by link weight. A single
link preserves its input. Fixed-depth projection retains terminal axes.
Arithmetic addition and subtraction clamp each coordinate to [-1, 1].

Within one role, match axes by identity across abstraction depths.
An explicitly named ancestor sets the comparison depth of that branch.
A finer label below it adds no unmatched mass. Siblings retain their
differences. The left operand is the request and the right operand is
the candidate. Only the request contributes to the denominator. An attribute
specified on only one side is omitted at the coarser resolution.
When both sides supply a value, compare their signed coordinates. A slot uses its source as the request, a lookup uses
the supplied description, and substitution uses the original operation.

For specificity weights `w`, signed affinity is
`sum(w * sign(x*y) * min(abs(x), abs(y))) / sum(w * abs(x))`, or zero
for zero request mass. Unsigned relatedness omits the sign. Both are
directional. Each axis weight is divided among its distinct requested
strengths.

- An explicit slot axis compares available attribute values first.
  Otherwise compare inherited features under that axis, including
  the axis itself. The slot weight sets importance.
- Without explicit weights, a source with properties selects its own axes.
  Otherwise compare the source meaning with the compiled operand meaning.
- A missing comparison supplies no evidence. An explicit origin comparison
  adds one log unit for agreement or subtracts one for disagreement,
  scaled by confidence. Unknown origins contribute zero.

## Relative weights

By default a spelling divides mass among meanings and then among variants
of each meaning. Imported entries can supply explicit priors.

A reading starts with the sum of the log priors of its lexical senses.
A shared token contributes once. Implicit nodes have no lexical prior.
An observation contributes `confidence * affinity * importance` for each distinct
comparison in the reading. The default confidence is 1. Values in [0, 1]
scale the observation separately from the specificity already used by
the semantic comparison. Zero affinity adds zero to the log weight.
These relative weights are uncalibrated.

Each unqualified subject binding starts with an equal share of the reading's mass.
Pending alternatives carry their own binding, lexical prior, comparison
contributions and observation provenance. Neutral bindings can be shared.
A joint path contains each turn's own log weight. There is no
cumulative score on a concept address.

When answering, observations already present in the projected path
are excluded from further scoring. Other active observations can support
the same reference. For one subject, let b be a
binding's log prior and g its comparison score. The contribution is
`logsumexp(b + g) - logsumexp(b)` over alternative readings, so the
prior is not learned again. This conditional view is distinct from the
joint path in which the two references can differ. It does not assign
prior odds to a new individual versus a previously mentioned one.
Superseded groups cease to contribute.

Independent groups combine by adding log weights. When mutually
exclusive paths have the same result, log-sum-exp adds their mass.
Chart compaction, projection and overwriting use this same rule.
Pending branches store normalized log weights and separate evidence.
After a statement is accepted, repeating its explicit ID skips the update.
Omitting the ID treats each statement as a fresh observation.

```python
from slang_language import Engine, load_knowledge

engine = Engine(load_knowledge("datasets/spatial-world"))
engine.interact("mouse belongs in office", observation_id="observation-1")
result = engine.interact("computer-mouse home?")
for candidate in result.execution.candidates:
    print(candidate.value, candidate.weight)
```

An answer candidate represents the whole set of simultaneous values.
A path with no supported answer contributes its mass to `None`.
Within a path, query readings share its mass in proportion to their
weights, splitting among matching subjects. The same answer in separate
paths accumulates their mass. The rendered response
still requires agreement. No confidence cutoff is implied.
The CLI exposes candidate and pending weights with `--trace`.

## Compiled meaning

`Formation.meaning(space)` projects a complete reading without committing
any edits. Each level maps a role path to a sparse, unweighted vector.
The empty path holds the direct labels at depth zero and their ancestors
at higher resolutions. Inherited attribute values and local modifications
occupy separate paths. Explicit removals stay distinct from missing values.
The low-level `Composition.vector` returns just the direct labels.

The compiler retains each operation concept and nests arguments under operation roles.
For example, reversing the operands of a location assignment exchanges
their roles. The original formation retains the complete slot structure.
The initial projection describes the requested operation. For each
binding, read the current attributes in its branch and substitute
the operands into the operation. Recompute the affected subexpressions.
Unsigned relatedness measures operand overlap. Signed agreement compares
the requested and substituted operations before their effects run.

A structure can combine required slots with nested formulas such as
`["subtract", "a", ["and", "a", "b"]]`. Within each role path, AND
takes the smaller absolute strength with the shared sign, or zero across
opposite signs. Addition and subtraction saturate to [-1, 1].
`["not", "a"]` reverses the selected direct coordinates. Negating red
leaves its parent color intact. Missing coordinates have zero strength.
Pair repeated occurrences in projection order without averaging inputs.
The same inherited axis can occur at unequal depths in the operands.

Specificity only enters scoring. Signed agreement uses the overlap of
magnitudes with the sign of their product. Relatedness uses unsigned
overlap. Each distinct strength of a coordinate contributes once, even when
several paths reach it. A matching label and its inherited axes all contribute.
Only explicit opposition suppresses equal ancestors of the opposing value.
Scoring pools coordinates across depths after alignment. There is no
separate score per depth. An explicitly named ancestor
sets the resolution for the matching label, leaving independent labels
and roles intact.

Try the [fixture](../examples/composition/knowledge.json).

```python
from slang_core.scoring import meaning_affinity
from slang_language import Engine, load_knowledge

world = load_knowledge("examples/composition/knowledge.json")
engine = Engine(world)
(tree,) = engine.compose("red cup common blue cup")
common = tree.meaning(world.space)
assert common.at(0).coordinates == {"cup": 1}
assert common.at(1, "attribute", "color").coordinates == {"color": 1}
a, b = (child.meaning(world.space) for child in tree.arguments)
print(meaning_affinity(world.space, a, b))
```

The contrast formula leaves only red and blue on the color path at
depth zero. No cup or container activation survives subtraction.

## Source confidence and memory

Source confidence scales evidence without selecting a binding. The
following initial choices are experimental. Within a branch, multiply
the source confidence by the unsigned relatedness of a supplied
description. If the operand has no description, use its marginal
target weight across interpretations of the current branch. If
multiple descriptions qualify one target, the weakest match bounds
the strength of its edits. These weights are uncalibrated.

Static facts start at 1. Member edits retain the strongest evidence
per sign. Weaker assignments remain available for comparison with
later expectations even when the active value stays unchanged. Repeated
claims do not sum their strengths. The transition width is zero.
Stronger evidence wins and equal strength follows operation order.
An unopposed full-strength replacement requires no confidence record.
