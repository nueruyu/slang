# Concept slots and operations

A lexical form can name several senses. Each sense ID independently binds
a meaning, a grammar shape and an optional operation. The bindings table
also covers implicit constituents. The grammar can be inspected without
evaluating semantic constraints.

- A concept has a sparse, immutable vector. Updating an attribute leaves
  that vector untouched.
- A shape defines slot order, types, optionality, target sharing and the
  exposed grammatical result. It inherits from at most one parent.
- An operation declares how to use bound arguments, which axes to check
  and which attribute to read or change. Slot numbers are zero-based.
- A dialogue owns a heap. Both attribute keys and values are concept
  addresses. Static addresses are vocabulary IDs. Temporary and retained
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
assert state.heap.read("cup", "location") == "kitchen"
assert engine.interact("cup what-color?").output == "red"
```

Use `--trace` to inspect effects, axis evidence, comparisons, conflicts,
committed references and query results.
Operation-based answers currently realize one lexical value. They do not
generate full sentences.

## Formation and evaluation

The incremental chart indexes contiguous spans by exposed grammatical
type and ancestors. A result index forwards its grammatical head.
A predicate can share the enclosing subject. Implicit formations always
start with a child. Declare `"implicit": true` on bindings that can be
introduced without a token. This flag defaults to false. Adding a spelling
to the lexicon leaves this behavior unchanged. Repeated optional slots consume phrases in input order.
Roles are resolved by bind operations, so the two orders of a preposition
pair can produce the same assignment. Duplicate roles conflict.

Both readings of `red cup at kitchen` yield the same attribute writes.
A shared constituent executes once. A simple assignment takes its source
sense as the value by default. An explicit operand selects a child.
A requested role selects a bound value from the specified operand.
A binding in another slot cannot supply it. Conflicting writes to one
attribute invalidate that interpretation, regardless of traversal order.
A positive assignment and exclusion of a different value agree. An absent
destination clears the current value when the change itself is complete.
Redirection changes the attribute of the nested operation. An absent
nested effect invalidates the reading.

A trailing question mark or a read operation makes the turn read-only.
Queries support a single attribute across alternative subjects. Assignment
modifiers require a known matching value in the same branch as the answer.
The result must agree in every branch. Unsupported questions, including
multiple reads and yes/no questions, return unknown.

Use `requires` to check the grammatical head of a slot. Use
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

There is no general
cross-turn constraint solver or inferred identity for two instances of the
same noun. The sample worlds use a single subject per lexical sense.

Addition and subtraction saturate each coordinate in [0, 1] and allocate
a fresh meaning. If a required input is missing in any branch, execution
abstains without partially updating the turn. Predicate negation can record one excluded value through
a dynamic reference. An exclusion cannot answer a positive query or supply
an arithmetic input. It preserves a different known positive value.
Repeated exclusions, double negation and arbitrary logical scope are
outside this experiment. Dynamic values without a lexical realization
remain available by reference and currently render as unknown.

Temporary addresses are discarded at scope exit. Publication traces
dynamic reachability through keys and values from static roots and pending
branches, including cycles. Replacing Memory starts a fresh dialogue.
The shape index and cached abstraction levels are vocabulary-local.
Chart ambiguity can still grow exponentially. Dense GPU storage and
cross-device execution have not been evaluated.
