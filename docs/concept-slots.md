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
    print(reading.requirements, reading.effects, reading.score)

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

Use `--trace` to inspect effects, axis evidence, comparisons, conflicts,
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
selects a target slot, attribute and primitive `action`. An expression
produces an edit to a set. A statement publishes an edit, a query reads
an attribute and a role supplies a reference to a surrounding operation.
The primitives are set union with one member (`include`), set difference
(`remove`), replacement (`assign`), lookup (`read`) and numerical vector
arithmetic (`add` and `subtract`).

A wrapper selects a shared slot with `predicate`. It consumes that slot's
effect, preserving its target and value. An optional `attribute` changes
the destination independently of the action. With no `transforms`, the
action passes through. An explicit map lists the accepted input actions
and the resulting action for each. Unlisted inputs invalidate the reading.

For example, the spatial copula consumes its second slot as a statement.

```json
{"result_kind":"statement","predicate":1}
```

Thus a property addition stays an addition and a location replacement
stays a replacement. The explicit color link declares its own conversion
from inclusion to replacement. An expression cannot consume a completed
statement or query as a subject. Scope follows the slot tree from the
inside out. No token order heuristic or numerical precedence table is used.

An open shared slot can be filled through another open shared slot.
For example, `not (not red)` and `(not not) red` have the same final
argument bindings. The chart retains their partitions on one formation.
A trace triple gives the zero-based start, split and exclusive end of
a shared span. Different argument bindings remain separate readings.
The spatial dictionary maps inclusion and assignment to removal, and
removal to inclusion. Changing this map changes both bound and unbound
expressions. The interpreter does not count occurrences of a word.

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

A shared constituent executes once. A simple assignment takes its source
sense as the value by default. An explicit operand selects a child.
A requested role selects a bound value from the specified operand.
A binding in another slot cannot supply it. Conflicting writes to one
attribute invalidate that interpretation, regardless of traversal order.
Edits of distinct set members commute. An absent
destination clears the current value when the change itself is complete.
Redirection changes the attribute of the nested operation. An absent
nested effect invalidates the reading.

A trailing question mark or a read operation makes the turn read-only.
Queries support a single attribute across alternative subjects. An exact
construction identifies the subject even after a property changes. Without
an exact name, modifiers filter candidates using construction properties
and current facts in the branch that supplies the answer. Bare writes
target a single known subject. A choice between multiple known subjects
causes abstention.
The complete value set must agree in every branch. Values from competing
interpretations are never combined into a single set. Unsupported questions, including
multiple reads and yes/no questions, return unknown.

Use `requires` to check the folded value of a slot. Its direct labels form
level zero. Each step follows the labels of the preceding level.
For `red cup`, the first row contains `cup` and the next row contains
the labels of `cup`. Color values do not become subject coordinates. Turn-local projections
share matching coordinate rows, while distinct construction values and
ordered evidence remain separate. Chart packing reuses completed pure
expressions on the current frontier. Diagnostic expansion remains exhaustive. Use
`requires_source` to check the source concept of the constituent itself.
Both map slot indices to axes. For example, in `ball color blue`, the
source of the predicate is blue and its shared head is the ball.

Each operand requirement measures its named axis across the abstraction
levels where that axis occurs. Mean strength per requirement and the
product across distinct requirements give a diagnostic score. Repeated
checks on the same concept and axis remain visible in the trace. Viability
checks each factor before multiplication to avoid underflow. Missing evidence
for a required axis gives zero. Positive scores survive without a winner
threshold. A relation may request comparison on a semantic branch.
The trace records the depth of each observed coordinate, starting at zero.
Weighted Dice compares only the selected features using the vocabulary's
specificity weights. The requirement mean still measures membership in
one named axis, independently of branch comparison. If another interpretation
has positive support, disjoint features count against a reading. Missing
features leave it undecided. Two positive readings stay separate.

## Publication and lifetime

Evaluate each reading against the same snapshot. Publish common writes
and retain the remaining alternatives as a group per turn. Replacing an
attribute across every branch supersedes older values. A query may use
a shared result across ambiguous subjects when each branch supports it.
A query for one specific subject cannot borrow the other subject's evidence.
Each pending group maps patches to sets of (operation score, comparison
affinities). Distinct evidence survives even when patches coalesce. These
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
