# Shapes, slots and effects

The spatial world stores concepts in `core/concepts` and named structures in
`core/shapes.json`. Each slot can own an effect. Multiple slots may contribute simultaneous edits.
Targets are resolved before checking whether two edits conflict. For example, the position
structure binds two local names.

```json
{
  "position": {
    "slots": {
      "subject": {
        "effect": {
          "result_kind": "statement",
          "action": "assign",
          "attribute": "location",
          "operand": "location"
        }
      },
      "location": {}
    }
  }
}
```

By default, the owner is the target and the operand names another slot.
An operand slot can instead name a local `target`. An unbound optional slot
contributes no assignment.
The loader validates those names and compiles local indices. English shapes
under `language/en/shapes.json` specify how to find the arguments. The
lexicon connects a surface form to a concept and a shape, optionally adding
the structure that supplies its effect. For example, the entry for red is

```json
{
  "red": [
    {"concept": "red", "shape": "adjective", "structure": "modify"},
    {"concept": "red", "shape": "noun"}
  ]
}
```

Both variants use the same meaning. The adjective exposes a target for
modification. The noun can stand alone. A form distributes mass among
meanings, then among the variants of each meaning. Imported vocabulary can
still supply explicit priors. The example worlds require none.

A relation can supply a named value such as origin or destination within a
path. The subject slot of a movement explicitly clears its previous location.
The optional path slot assigns its destination to the subject. A simultaneous
assignment supplies the replacement value on a cleared axis. This works
independently of slot order. A missing required operand invalidates the reading. A comparison with the origin reads the current
attribute before the change. Agreement adds one log unit and disagreement
subtracts one, scaled by confidence. Unknown evidence contributes zero.
This experimental weighting preserves both possibilities. It does not infer
the chronological order of observations.

Each bound connection can declare a positive `weights` map by axis.
Compare attribute values separately from labels so a color change cannot
alter the spatial resolution of the subject. For a semantic branch, pool
corresponding levels by shared specificity. Otherwise
the source's attributes select the axes, or a pair without such attributes
uses corresponding abstraction levels weighted by shared specificity.

## Relative weights

A reading starts with the sum of the log priors of its lexical senses.
A shared token contributes once. Implicit nodes have no lexical prior.
An observation contributes `confidence * affinity * importance` for each distinct
comparison in the reading. The default confidence is 1. Values in [0, 1]
scale the observation separately from the specificity already used by
the semantic comparison. Zero affinity adds zero to the log weight.
These relative weights are uncalibrated.

Each unqualified subject binding starts with an equal share of the reading's mass.
Pending alternatives carry their own binding, lexical prior, comparison
contributions and observation number. Neutral bindings can be shared.
A joint path contains each turn's own log weight. There is no
cumulative score on a concept address.

When answering, observations already present in the projected path
are excluded from further scoring. Other active observations can support
a shared reference in either time direction. For one subject, let b be a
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
A repeated explicit observation ID is ignored within the dialogue.
Omitting the ID treats each input as a fresh observation.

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

## Publication and lifetime

Evaluate each reading against the same snapshot. Publish common writes
and retain the remaining alternatives as a group per turn. Replacing an
attribute across every branch supersedes older values. A query may use
a shared result across ambiguous subjects when each branch supports it.
A query for one specific subject cannot borrow the other subject's evidence.
Each pending group maps patches to weighted support and comparison evidence.
Distinct evidence survives even when patches coalesce. These
numbers do not establish a threshold for committing an interpretation.
The committed patch includes removals when competing replacements hide
a previously committed value. A missing write leaves the earlier value
intact in that branch, while an explicit clear masks it.

Filtered questions project pending groups onto the requested attributes.
Negation and arithmetic also carry forward attributes correlated with
their operands, including links through earlier groups. Identical snapshots
merge after each group, retaining distinct support values. Independent
groups outside the projection remain separate. The number of distinct
snapshots can still grow exponentially within a connected group.

Two individuals with the same exact construction are not distinguished.
There is no general cross-turn identity solver.

Addition and subtraction saturate each coordinate in [0, 1] and allocate
a fresh meaning. A reading missing an arithmetic input cannot publish a partial update.
Other valid readings remain eligible in their own branches. Set difference removes only
the requested member. A locally empty result can mask inherited values
without allocating a new concept. Explicit removals are tracked as branch-local update path, separate
from the attribute members. A later inclusion clears that member's
removal record and replacement resets the axis path. An unrelated
positive value does not prove a negative condition. Values without
a lexical realization currently render as unknown.

Temporary addresses are discarded at scope exit. Publication traces
dynamic reachability through keys and values from static roots,
published compound subjects and pending branches, including cycles. Replacing Memory starts a fresh dialogue.
The shape index and cached abstraction levels are vocabulary-local.
Chart ambiguity can still grow exponentially. Dense GPU storage and
cross-device execution have not been evaluated.
