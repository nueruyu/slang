from slang_core.semantic import SemanticVector, combine_values


def test_bounded_arithmetic_does_not_mutate_shared_operands():
    left = SemanticVector({"tone": 0.75, "size": 1})
    right = SemanticVector({"tone": 0.5, "other": 0.5})
    assert combine_values(left, right, "add").coordinates == {
        "tone": 1,
        "size": 1,
        "other": 0.5,
    }
    assert combine_values(left, right, "subtract").coordinates == {
        "tone": 0.25,
        "size": 1,
        "other": -0.5,
    }
    assert left.coordinates["tone"] == 0.75
