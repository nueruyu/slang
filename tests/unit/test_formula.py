import pytest
from slang_core.knowledge import attach_effect
from slang_core.relational import Shape, Slot
from slang_core.semantic import Concept, SemanticSpace, SemanticVector, intersection


def test_overlap_preserves_specific_and_abstract_axes_without_changing_inputs():
    space = SemanticSpace(
        [
            Concept("cup", {"container"}),
            Concept("container"),
            Concept("red", {"color"}),
            Concept("blue", {"color"}),
            Concept("color"),
        ]
    )
    a = SemanticVector({"cup": 0.5, "red": 1})
    b = SemanticVector({"cup": 1, "blue": 1})
    result = intersection(space, a, b)
    assert result.coordinates == {
        "cup": 0.5 * space.weights["cup"],
        "container": 0.5 * space.weights["container"],
        "color": space.weights["color"],
    }
    assert result == intersection(space, b, a)
    assert a.coordinates == {"cup": 0.5, "red": 1}
    assert not intersection(space, a, SemanticVector({})).coordinates


def test_shared_ancestor_at_different_depths_is_counted_once():
    space = SemanticSpace(
        [Concept("leaf", {"root", "mid"}), Concept("mid", {"root"}), Concept("root")]
    )
    result = intersection(
        space, space.project_concept("leaf"), space.project_concept("root")
    )
    assert result.coordinates == {"root": space.weights["root"]}


@pytest.mark.parametrize(
    "raw",
    [["and", "a", "missing"], ["unknown", "a", "a"], ["add", "a"], ["and", "a", "b"]],
)
def test_formulas_require_known_operations_and_required_inputs(raw):
    shape = Shape(
        "pair",
        declared_slots=(
            Slot("x", "value", name="a"),
            Slot("y", "value", name="b", optional=True),
        ),
    )
    with pytest.raises(ValueError):
        attach_effect(shape, {"slots": {"a": {}, "b": {}}, "formula": raw}, set())
