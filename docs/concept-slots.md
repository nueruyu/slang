# Concept slots and semantic axes

This experiment asks whether a concept can supply its own meaning to a
group of observations identified by temporal evidence. It exposes proposals
for inspection. It does not update memory or contribute to prediction scores.

## Try it

From the project root, with the package installed, run this Python snippet.

```python
from slang import Engine, load_knowledge
from slang.inference.slots import slot_bindings

world = load_knowledge("datasets/spatial-world")
prediction = Engine(world).interact("cup at kitchen").predictions[0]
for binding in slot_bindings(world, prediction):
    print(binding.source.concept.id, [t.concept.id for t in binding.candidates])
    for effect in binding.contributions(world.space, exclude_roots=frozenset({"grammar"})):
        print(effect.axis, effect.weight)
```

The result is a current_location contribution of 1 on the pair (cup, kitchen).
Substituting "in" changes the weight to 0.5 through its existing vector.

## Trial assumptions

- The only new lexical field is an optional nonnegative integer, slot_count.
  Omission means zero. Only a subset of the spatial vocabulary is annotated.
  Counts are provisional, particularly the three slots for motion.
- Use the same complete matches as the temporal connection graph for a single
  prediction. Deduplicate neighbors by position. Preserve observation order.
  Separate lexical assignments must be inspected separately.
- Emit proposals only if the number of distinct neighbors matches the count.
  Retain other candidates for diagnosis. This is a structural check only.
- Keep each source coordinate and its original weight, including explicit
  zeros. The example excludes axes with a positive path to grammar. This
  also excludes axes with mixed grammatical and semantic ancestry.
- Preserve the source occurrence. Red and blue have identical property
  vectors. The source distinguishes their values on the color_value axis.
  A contribution belongs to the whole target tuple. It never edits a noun
  definition or turns an individual concept into a permanent fact.

## Limits observed with the spatial vocabulary

| Input | Observation |
| --- | --- |
| red cup | The integration test adds an adjective-to-nominal pattern locally. The default inventory lacks this link. |
| red cup at kitchen | With that pattern both nouns are candidates for red. The location pair still resolves. |
| cup is red | The direct neighbor of red is the copula. The model has no rule for transferring the property through it. |
| cup move from garden to kitchen | The first preposition connects to both places. Reversing the phrases reverses the ambiguity. |
| fish belongs in pond | Both home and current location are proposed. Neither is committed. |
| cup at dog | The two positions fill both slots despite the weak semantic match. |
| cup at kitchen? | The same proposal appears as in the statement. A proposal cannot authorize a write. |

The next experiment should compare candidate selection using the existing
temporal and semantic evidence. It should test attachment and scope separately
from the question of whether a contribution constitutes an assertion.
Negation and coordination remain open.
