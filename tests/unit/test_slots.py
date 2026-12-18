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
