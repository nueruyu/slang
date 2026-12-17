# Concept slots and semantic axes

This experiment asks whether a concept can supply its own meaning to a
group of observations identified by temporal evidence. It exposes proposals
for inspection. It does not update memory or contribute to prediction scores.

## Try it

From the project root, with the package installed, run this Python snippet.

```python
from slang import Engine, load_knowledge
from slang.inference.slots import slot_interpretations

world = load_knowledge("datasets/spatial-world")
prediction = Engine(world).interact("cup at kitchen").predictions[0]
for interpretation in slot_interpretations(world, prediction):
    for binding in interpretation:
        print(binding.source.concept.id, [t.concept.id for t in binding.candidates])
        print([(m.pattern, m.cue_positions, m.position, m.score) for m in binding.matches])
        for effect in binding.contributions(world.space, exclude_roots=frozenset({"grammar"})):
            print(effect.axis, effect.weight)
```

The result is a current_location contribution of 1 on the pair (cup, kitchen).
Substituting "in" changes the weight to 0.5 through its existing vector.

## Composition

Each complete temporal match contributes one indivisible group of links
between adjacent lexical occurrences. Positions identify occurrences within
one lexical interpretation. A shared occurrence joins overlapping matches.
A source with slots receives neighbors in observation order. A noun with no
slots can still be a target.

The possibility space splits a conflict when the distinct targets exceed
a source's capacity. Each resulting graph contains every compatible match
that can still be added without displacing another. This keeps a complete
three-node match intact and also allows two shorter paths to meet at their
shared node. The graph can contain reciprocal links. It is never expanded
into a recursive tree.

Each yielded tuple is a separate graph. Bindings retain the original match
traces and scores, including multiple supports for one target tuple. A trace
shared by two bindings is still one observation. Enumeration order has no
ranking meaning. No combined score is defined here. Exhausting the iterator
can require exponentially many alternatives and visited states.

## Single inheritance

A lexical form may refer to several independent concepts. Each concept has
at most one structural `parent`. Missing parents place concepts at the root
of the hierarchy, including legacy entries. Named parents must exist. Loading
rejects multiple parents and cycles independently of semantic projection.

`Concept.slot_count` is the local declaration. `SemanticSpace.slot_counts`
resolves the nearest declaration once in parent-first order. A local zero
overrides inheritance. An undeclared root supplies zero. A binding carries
this effective capacity, even when the semantic projection changes.

The spatial vocabulary declares one slot on adjectival, two on relational
and home_relation, and three on spatial_change. The last two specialize
verbal. Each lexical sense names one parent. For example, the two senses
of key now inherit different counts. The previously unannotated adjective
key_importance gains a slot along with the other adjectives.

Weighted coordinates stay explicit for existing semantic comparisons. The
parent never enters a vector implicitly. A coordinate with the same ID can
carry separate evidence, including zero, without changing structural ancestry.
The experiment makes no automatic choice of a surviving target or operation.

## Sharing work

At each resolution an endpoint comparison can be shared across exactly equal
coordinate maps. This includes the distinction between absent and zero values.
Every concept ID retains its own result entry and its own prior. Semantic
equivalence alone does not establish structural equivalence.

An attachment source present only in single-link groups can be solved
independently. Its choices are expanded lazily alongside the remaining
coupled matches. This reduces repeated constraint checks. Exhaustive output
still scales with the number of interpretations. Coarse semantic matches
do not prune fine alternatives.

## Trial assumptions

- Use the same complete matches as the temporal connection graph for a single
  prediction. Deduplicate neighbors by position. Preserve observation order.
  Separate lexical assignments must be inspected separately.
- Emit proposals only if the number of distinct neighbors matches the count.
  Retain partial bindings within each graph for diagnosis. This is a structural check only.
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
| red cup at kitchen | With that pattern, two graphs retain the same location pair. The modifier matches cup (1.0000) or kitchen (0.9091). |
| cup is red | The direct neighbor of red is the copula. The model has no rule for transferring the property through it. |
| cup move from garden to kitchen | Two complete graphs include the expected assignment and one with a shared place. A third has a partially filled motion. Reversing the phrases reverses the ambiguity. |
| fish belongs in pond | Both home and current location are proposed. Neither is committed. |
| cup at dog | The two positions fill both slots despite the weak semantic match. |
| cup at kitchen? | The same proposal appears as in the statement. A proposal cannot authorize a write. |

The next experiment should compare candidate selection using the existing
temporal and semantic evidence. It should test attachment and scope separately
from the question of whether a contribution constitutes an assertion.
Negation and coordination remain open.
