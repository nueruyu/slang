import pytest

from slang.inference.slots import Occurrence, SlotBinding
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
