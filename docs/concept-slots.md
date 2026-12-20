# Concept slots and operations

A lexical form can name several senses. Each sense ID independently binds
a meaning, a grammar shape and an optional operation. The bindings table
also covers implicit constituents. The grammar can be inspected without
evaluating semantic constraints.

- A concept carries a set of label IDs and a mapping from attribute IDs
  to sets of value IDs. A value's own labels describe that value.
  Projection derives a sparse vector from the subject's labels.
- A shape defines slot order, types, optionality, target sharing and the
  exposed grammatical result. It inherits from at most one parent.
- An operation declares how to use bound arguments, which axes to check
  and which attribute to read or change. Slot numbers are zero-based.
- A dialogue owns a heap. Each attribute key and each member of its value set
  is a concept address. Static addresses are vocabulary IDs. Temporary and retained
  dynamic meanings use dialogue-local integers. These are logical addresses
  and do not imply a particular tensor layout.

## Inspect a turn

```python
from slang import Engine, load_knowledge

engine = Engine(load_knowledge("datasets/spatial-world"))
for reading in engine.interpret("red cup at kitchen"):
    print(reading.effects, reading.comparisons, reading.viable)

engine.interact("red cup at kitchen")
state = engine.memory.state(engine.knowledge)
subject, = state.heap.instances("cup")
assert state.heap.read(subject, "location") == "kitchen"
assert state.heap.read("cup", "color_value") is None
engine.interact("red cup is blue")
assert engine.interact("red cup what-color?").output == "blue red"
engine.interact("red cup is not red")
assert engine.interact("red cup what-color?").output == "blue"
assert engine.interact("red cup where?").output == "kitchen"
```

Use `--trace` to inspect effects, comparisons, conflicts,
committed references and query results.
Answers render the agreed set in concept ID order, separated by spaces.
The renderer does not generate full sentences.

## Formation and evaluation

The incremental chart indexes contiguous spans by exposed grammatical
type and ancestors. A result index forwards its grammatical head.
A predicate can share the enclosing subject. Implicit formations always
start with a child. Declare `"implicit": true` on bindings that can be
introduced without a token. This flag defaults to false. Adding a spelling
to the lexicon leaves this behavior unchanged. Repeated optional slots consume phrases in input order.
Roles are resolved by bind operations, so the two orders of a preposition
pair can produce the same assignment. Duplicate roles conflict.

The operation name is a dictionary key. Each definition declares a
`result_kind` (expression, statement, query or role). A direct definition
selects a target slot and primitive `action`. A direct expression uses
all attribute members of the source concept, including those inherited
through its labels. Attribute values are references and are never traversed
as parents. For example, the entry for `red` supplies
`"attributes": {"color_value": ["red"]}`. The same operation applies
to every modifier, including sources that supply several axes.

```json
{"result_kind":"expression","target":0,"action":"include"}
```

Each distinct pair produces one edit. The subject keeps its labels.
A direct statement or query specifies its attribute. A statement publishes an edit, a query reads
an attribute and a role supplies a reference to a surrounding operation.
The primitives are set union with one member (`include`), set difference
(`remove`), replacement (`assign`), lookup (`read`) and numerical vector
arithmetic (`add` and `subtract`).

A wrapper selects a shared slot with `predicate`. It consumes that slot's
effects, preserving each target and value. An optional `attribute` changes
the destination independently of the action. With no `transforms`, the
action passes through. An explicit map lists the accepted input actions
and the resulting action for each. Unlisted inputs invalidate the reading.

For example, the spatial copula consumes its second slot as a statement.

```json
{"result_kind":"statement","predicate":1}
```

Thus a property addition stays an addition and a location replacement
stays a replacement. The spatial dictionary has no standalone `color` predicate.
Use `cup is blue` for inclusion and `cup what-color?` for lookup. An expression cannot consume a completed
statement or query as a subject. Scope follows the slot tree from the
inside out. No token order heuristic or numerical precedence table is used.

An open shared slot can be filled through another open shared slot.
For example, `not (not red)` and `(not not) red` have the same final
argument bindings. The chart retains their partitions on one formation.
A trace triple gives the zero-based start, split and exclusive end of
a shared span. Different argument bindings remain separate readings.
The spatial dictionary maps inclusion and assignment to removal, and
removal to inclusion. With `"involutive": true`, applying the same
transformation twice restores the original action. A second negation
of an assignment therefore restores replacement and both endpoint
checks. The input to the transformation lives only during expression
evaluation. Ordinary maps still apply independently at every level.

Color words have a noun sense with an initial color attribute in addition
to the modifier sense. Each prior for a color sense is split evenly
between those two uses. Removing the only value of a color noun leaves
no labels or effective attributes. A bare adjective and a bare noun
remain alternative interpretations when grammar permits both.

An expression alone has no dialogue lifetime. Its value can be inspected
on the reading. The first statement about a compound initializes its
properties and writes the statement in a single patch. Subsequent updates
change the current facts while the construction remains immutable. The
heap indexes exact constructions by label set and property pairs. It does
not infer identity from similar vectors.

A read inherits the union of attributes from all labels, recursively,
including the subject's own vocabulary attributes. Each operator works on
the resulting set. A published result supplies the local value for that
axis on subsequent reads. Other axes continue to inherit. Removing one
member of a set leaves the others intact. No operation mutates a label
source through inheritance.

A reference assignment checks the final attribute on both the bound
subject and the referenced concept before comparing eligible readings.
An empty declaration such as `"attributes": {"location": []}` suffices.
Declarations on labels and current local bindings count. A new compound
is initialized before the check on either side. Its original construction
identifies it on future turns but does not supply a deleted attribute.
A compound used only as a reference expires with its last reference.
The assigned value is the address of the referenced concept. Its own
attribute value is never copied. A clear has only a subject to check.
The diagnostic tree retains the grammatical readings even when none can
write. An ineligible reading contributes no updates or pending branches.

An inclusion unions one member into the current set. With no previous
attribute, it creates the first local binding. It has no assignment check.

A shared constituent executes once. A simple assignment takes its source
sense as the value by default. An explicit operand selects a child.
A requested role selects a bound value from the specified operand.
A binding in another slot cannot supply it. Conflicting writes to one
attribute invalidate that interpretation, regardless of traversal order.
Edits of distinct set members commute. An assignment can explicitly set
`"clear_on_missing": true` to make a missing operand clear the current
value, including an inherited one. This is how movement without a
destination makes the current position unknown. Other assignments
require an operand when a role or operand slot is specified.
Redirection changes the attribute of the nested operation. An absent
nested effect invalidates the reading.

A trailing question mark or a read operation makes the turn read-only.
Queries support a single attribute across alternative subjects. An exact
construction identifies the subject even after a property changes. Without
an exact name, modifiers filter candidates using construction properties
and current facts in the branch that supplies the answer. For an unqualified name, a write considers the same addresses as a
query: the named concept and each existing construction with that direct
label. Candidate addresses are captured before this turn creates any
new terms. All edits of one subject in a reading share the same address.
Different resulting patches remain alternatives, including when there
is only one known construction. An exact construction can still be
addressed explicitly.
The complete value set must agree in every branch. Values from competing
interpretations are never combined into a single set. Unsupported questions, including
multiple reads and yes/no questions, return unknown.

Slot types govern grammatical connections. Missing semantic labels no
longer reject a reading or supply an operation score. Viability records
structural and effect conflicts. In particular, a grammatical movement
can now have an implausible subject or destination.

For `red cup`, level zero contains `cup` and the next level contains
the labels of `cup`. Color values do not become subject coordinates.
A relation may request comparison on a semantic branch with `compare_on`.
Weighted Dice compares the selected features using vocabulary specificity.
A zero affinity records disjoint observed features. A missing comparison
means the relevant features were unavailable. Neither excludes a reading.
For example, both senses of `mouse` remain possible after
`mouse belongs in office`. Their respective affinities stay with the
pending writes. A shared answer to `mouse home?` is available even when
`computer-mouse home?` has no agreed answer.

## Relative weights

A reading starts with the sum of the log priors of its lexical senses.
A shared token contributes once. Implicit nodes have no lexical prior.
An observation contributes `confidence * affinity` for each distinct
comparison in the reading. The default confidence is 1. Values in [0, 1]
scale the observation separately from the specificity already used by
the semantic comparison. Zero affinity adds zero to the log weight.
These relative weights are uncalibrated.

Each unqualified subject binding starts with an equal share of the reading's mass.
After binding, a statement adds the dialogue's accumulated log evidence for
each distinct target address once. Query readings use the same context for
matching subjects without recording new evidence. Neither word spelling nor
the attribute being changed identifies a subject.

For one subject, let b be a binding's log prior before context and g the
new comparison score for that subject. The turn contributes
`logsumexp(b + g) - logsumexp(b)` over executable bindings of that subject.
This averages alternative readings in weight space. It excludes lexical
bias and previous context from the increment. A binding executable in
several snapshots still contributes once. Discarding a dynamic address
also discards its context.

This is a forward update. For example, after `mouse belongs in office`,
`mouse at garden` gives the device binding about 0.731 instead of 0.5.
The earlier group's weights stay as recorded. Later bindings may select
a different address, so both same- and different-subject histories remain.
This does not resolve distinct individuals represented by one address.

Independent groups combine by adding log weights. When mutually
exclusive paths have the same result, log-sum-exp adds their mass.
Chart compaction, projection and overwriting use this same rule.
Pending branches store normalized log weights and separate evidence.
A repeated explicit observation ID is ignored within the dialogue.
Omitting the ID treats each input as a fresh observation.

```python
from slang import Engine, load_knowledge

engine = Engine(load_knowledge("datasets/spatial-world"))
engine.interact("mouse belongs in office", observation_id="observation-1")
result = engine.interact("computer-mouse home?")
for candidate in result.execution.candidates:
    print(candidate.value, candidate.weight)
```

An answer candidate represents the whole set of simultaneous values.
A history with no supported answer contributes its mass to `None`.
Within a history, query readings share its mass in proportion to their
weights, splitting among matching subjects. The same answer in separate
histories accumulates their mass. The example gives approximately 0.731
to office and 0.269 to an unanswered history. The rendered response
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
a fresh meaning. If a required input is missing in any branch, execution
abstains without partially updating the turn. Set difference removes only
the requested member. A locally empty result can mask inherited values
without allocating a new concept. An unrelated positive value does not
prove a negative condition. Values without
a lexical realization currently render as unknown.

Temporary addresses are discarded at scope exit. Publication traces
dynamic reachability through keys and values from static roots,
published compound subjects and pending branches, including cycles. Replacing Memory starts a fresh dialogue.
The shape index and cached abstraction levels are vocabulary-local.
Chart ambiguity can still grow exponentially. Dense GPU storage and
cross-device execution have not been evaluated.
