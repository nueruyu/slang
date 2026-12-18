# Concept slots

A word can name several independent concepts. Each concept has a semantic
vector and one shape. A shape inherits slots from a single parent unless it
declares its own list. An empty list explicitly clears the inherited slots.

## Inspect a phrase

```python
from slang import Engine, load_knowledge
from slang.inference.slots import SlotChart

world = load_knowledge("datasets/spatial-world")
for reading in Engine(world).compose("red cup at kitchen"):
    print(reading.source.concept.id, reading.head.concept.id, reading.complete)

chart = SlotChart(world)
for word in "cup move from garden to kitchen".split():
    readings = chart.add(word)
    print(word, [(r.complete, tuple(r.vacancies)) for r in readings])
```

A formation records the source occurrence and its arguments in slot order.
The two complete readings are `at(red(cup), kitchen)` and
`red(at(cup, kitchen))`. Both expose the cup. The second keeps the whole
relation as the modifier's argument. No contiguous constituent lets the
modifier reach across the cup and the relation to the kitchen.

## Structural constraints

- A typed slot accepts its named shape or a subtype on the specified side.
  Required slots on the same side fill in order. Either-side slots can
  fill in either order. Positive required coordinates must be present and
  positive. A zero requirement matches any inactive coordinate, including an omitted one.
- A result shape names the type exposed to the next operation. A result
  index forwards a required argument's head and exposed shape. A slot with
  `share_target` can pass that same argument to an open predicate target.
  The formation retains the original operands and their positions.
- A concept without a word can start from a matching child. For example,
  a route can contain an origin, destination or both. Empty routes are
  never seeded. Each implicit concept can wrap a span once per closure chain.
- Completion allows optional vacancies. After `cup move from garden`, the
  open destination has path `(1, 1)`. Appending `to` leaves the required
  place open at `(1, 1, 0)`. Earlier snapshots remain intact.

The chart caches contiguous spans and indexes exposed shapes and ancestors.
Appending one token visits only spans ending at that token. There are
quadratically many spans and cubically many split points. Ambiguity can
still produce exponentially many trees. No beam discards alternatives.

## Prediction and migration

Replace slot counts with slot lists in the shape registry. Remove the
separate temporal directory or inline pattern list. A semantic anchor
and a constrained slot yield a directed alignment pair. Unanchored
constructions with ordered semantic slots express longer observations,
including dialogue boundaries. Semantic-only slots supply soft evidence
to alignment and do not seed typed phrase candidates. Identical paths
contribute once. The alignment kernel still handles omissions and noise.

The chart is read-only. Its trees and axis contributions are available for
inspection. Prediction uses the slot-derived alignment paths and the
existing lexical priors. It does not rank the trees or write their effects
into memory. Splitting a word into senses can therefore change prediction
even when those senses have identical vectors.
