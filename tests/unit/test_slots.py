import json

import pytest

from slang import load_vocabulary
from slang.inference.slots import Occurrence, SlotBinding
from slang.possibility import compatible_attachments
from slang.semantic import Concept, SemanticSpace, SemanticVector, Shape


@pytest.mark.parametrize("invalid", [True, -1, 1.5, "1"])
def test_slot_count_is_a_nonnegative_integer(invalid):
    with pytest.raises(ValueError, match="Slot count"):
        Shape("operator", declared_slots=invalid)


def test_zero_is_explicit_and_repeated_occurrences_remain_distinct():
    noun = Concept("n", SemanticVector({}))
    axis = Concept("property", SemanticVector({}))
    operator = Concept(
        "r", SemanticVector({"property": 0}), shape=Shape("binary", declared_slots=2)
    )
    space = SemanticSpace([noun, axis, operator])
    targets = (Occurrence(0, noun), Occurrence(2, noun))
    binding = SlotBinding(Occurrence(1, operator), targets)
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


def test_structural_inheritance_is_independent_of_semantic_projection():
    base = Shape("base", declared_slots=1)
    intermediate = Shape("subtype", parent=base)
    inherited = Shape("leaf", parent=intermediate)
    blocked = Shape("blocked", parent=base, declared_slots=0)
    axis = Concept("axis", SemanticVector({}), shape=Shape("other", declared_slots=3))
    vector = SemanticVector({"axis": 1})
    a = Concept("a", vector, shape=inherited)
    b = Concept("b", vector, shape=blocked)
    space = SemanticSpace([a, b, axis])
    assert a.shape.slot_count == 1
    assert b.shape.slot_count == 0
    assert space.project_concept("a", 1) == space.project_concept("b", 1) == vector


@pytest.mark.parametrize(
    ("shapes", "reference", "error"),
    [
        ({"a": {"parent": ["b", "c"]}}, "a", "single known parent"),
        ({"a": {"parent": "b"}}, "a", "single known parent"),
        ({"a": {"parent": "b"}, "b": {"parent": "a"}}, "a", "cycle"),
        ({"a": {}}, "missing", "single known shape"),
        ({"a": {}, "b": {}}, ["a", "b"], "single known shape"),
    ],
)
def test_invalid_shape_references_are_rejected(tmp_path, shapes, reference, error):
    (tmp_path / "shapes.json").write_text(json.dumps(shapes))
    for section, data in [
        ("concepts", {"x": {"vector": {}, "shape": reference}}),
        ("lexicon", {}),
    ]:
        (tmp_path / section).mkdir()
        (tmp_path / section / "entries.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_vocabulary(tmp_path)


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
