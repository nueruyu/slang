import pytest

from slang.inference.slots import Occurrence, SlotBinding
from slang.possibility import compatible_attachments
from slang.semantic import Concept, SemanticSpace, SemanticVector


@pytest.mark.parametrize("invalid", [True, -1, 1.5, "1"])
def test_slot_count_is_a_nonnegative_integer(invalid):
    with pytest.raises(ValueError, match="Slot count"):
        Concept("x", SemanticVector({}), slot_count=invalid)


def test_zero_is_explicit_and_repeated_occurrences_remain_distinct():
    noun = Concept("n", SemanticVector({}))
    axis = Concept("property", SemanticVector({}))
    operator = Concept("r", SemanticVector({"property": 0}), slot_count=2)
    space = SemanticSpace([noun, axis, operator])
    targets = (Occurrence(0, noun), Occurrence(2, noun))
    binding = SlotBinding(
        Occurrence(1, operator), targets, capacity=space.slot_counts["r"]
    )
    (effect,) = binding.contributions(space, exclude_roots=frozenset())
    assert effect.targets == targets
    assert (effect.axis, effect.weight) == ("property", 0)


def test_indivisible_matches_cannot_exchange_endpoints():
    first = frozenset({(2, 0), (2, 4)})
    second = frozenset({(2, 1), (2, 3)})
    for paths in [(first, second), (second, first, second)]:
        rows = list(compatible_attachments(paths, {2: 2}))
        assert len(rows) == 2
        assert set(rows) == {first, second}


def test_shared_match_requires_both_sources_to_accept_it():
    shared = frozenset({(1, 2), (2, 1)})
    left = frozenset({(1, 0)})
    right = frozenset({(2, 3)})
    rows = compatible_attachments((shared, left, right), {1: 1, 2: 1})
    assert set(rows) == {shared, left | right}


def test_single_inheritance_ignores_weighted_neighbors_and_respects_explicit_zero():
    empty = SemanticVector({})
    base = Concept("base", empty, slot_count=1)
    other = Concept("other", empty, slot_count=3)
    intermediate = Concept("subtype", empty, parent=base.id)
    leaf = Concept("leaf", SemanticVector({"other": 1}), parent=intermediate.id)
    blocked = Concept("blocked", empty, slot_count=0, parent=base.id)
    space = SemanticSpace([leaf, blocked, intermediate, other, base])
    assert space.slot_counts[leaf.id] == 1
    assert space.slot_counts[blocked.id] == 0
    assert space.project_concept(leaf.id, 1) == SemanticVector({"other": 1})


def test_invalid_structural_hierarchies_are_rejected():
    empty = SemanticVector({})
    with pytest.raises(ValueError, match="single parent"):
        Concept("leaf", empty, parent=["a", "b"])
    child = Concept("a", empty, parent="b")
    with pytest.raises(ValueError, match="Unknown parent"):
        SemanticSpace([child])
    with pytest.raises(ValueError, match="cycle"):
        SemanticSpace([child, Concept("b", empty, parent="a")])


def test_independent_choices_and_coupled_matches_agree_with_exhaustive_search():
    from itertools import product

    groups = (
        frozenset({(0, 1), (1, 0)}),
        frozenset({(0, 2)}),
        frozenset({(1, 3)}),
        frozenset({(4, 1)}),
        frozenset({(4, 2)}),
        frozenset({(4, 3)}),
    )
    capacities = {0: 1, 1: 1, 4: 2}
    valid = set()
    for flags in product((False, True), repeat=len(groups)):
        edges = frozenset().union(*(g for g, keep in zip(groups, flags) if keep))
        if all(sum(s == i for s, _ in edges) <= n for i, n in capacities.items()):
            valid.add(edges)
    expected = {edges for edges in valid if not any(edges < other for other in valid)}
    rows = list(compatible_attachments(groups, capacities))
    assert set(rows) == expected
    assert len(rows) == len(expected)
