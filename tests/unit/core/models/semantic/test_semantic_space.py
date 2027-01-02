import pytest
from slang_core.models.semantic import Concept, SemanticSpace, SemanticVector


def test_abstraction_follows_multiple_axes_and_recurses() -> None:
    space = SemanticSpace(
        [
            Concept("root", SemanticVector({})),
            Concept("physical", SemanticVector({"root": 1.0})),
            Concept("spatial", SemanticVector({"root": 0.5})),
            Concept("object", SemanticVector({"physical": 1.0, "spatial": 0.5})),
            Concept("location", SemanticVector({"spatial": 1.0})),
        ]
    )

    levels = space.abstraction_levels(SemanticVector({"object": 0.8, "location": 0.0}))

    assert len(levels) == 3
    assert levels[1].coordinates == {
        "physical": 0.8,
        "spatial": pytest.approx(0.4 / 1.5),
    }
    assert levels[2].coordinates == {
        "root": pytest.approx((0.8 + 0.5 * 0.4 / 1.5) / 1.5)
    }


def test_unknown_coordinate_is_not_zero() -> None:
    space = SemanticSpace(
        [
            Concept("parent", SemanticVector({})),
            Concept("child", SemanticVector({"parent": 1.0})),
        ]
    )

    assert space.abstract(SemanticVector({})).coordinates == {}
    assert space.abstract(SemanticVector({"child": 0.0})).coordinates == {"parent": 0.0}


def test_vector_is_a_snapshot() -> None:
    coordinates = {"axis": 0.5}
    vector = SemanticVector(coordinates)
    coordinates["axis"] = 1.0
    assert vector.coordinates["axis"] == 0.5


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_coordinates_are_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="Invalid semantic coordinate"):
        SemanticVector({"axis": value})


def test_unknown_axis_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown concept references"):
        SemanticSpace([Concept("child", SemanticVector({"missing": 1.0}))])


def test_cycle_is_rejected() -> None:
    with pytest.raises(ValueError, match="Cyclic semantic abstraction"):
        SemanticSpace(
            [
                Concept("a", SemanticVector({"b": 1.0})),
                Concept("b", SemanticVector({"a": 1.0})),
            ]
        )


def test_project_preserves_terminal_axes_at_mixed_depths() -> None:
    space = SemanticSpace(
        [
            Concept("root", SemanticVector({})),
            Concept("other", SemanticVector({})),
            Concept("parent", SemanticVector({"root": 0.5})),
            Concept("child", SemanticVector({"parent": 1.0, "other": 0.5})),
        ]
    )
    vector = SemanticVector({"child": 0.8, "other": 0.2})

    assert space.project(vector, 0) == vector
    assert space.project(vector, 1).coordinates == {
        "parent": 0.8,
        "other": pytest.approx(0.4),
    }
    assert space.project(vector, 2).coordinates == {
        "root": 0.8,
        "other": pytest.approx(0.4),
    }
    assert space.project(vector, 8) == space.project(vector, 2)


@pytest.mark.parametrize("activation", [-1.1, 1.1])
def test_numeric_arithmetic_does_not_expand_parent_activation_range(activation):
    with pytest.raises(ValueError, match="Parent activations"):
        Concept("leaf", SemanticVector({"parent": activation}))
