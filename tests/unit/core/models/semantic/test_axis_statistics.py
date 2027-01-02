import pytest
from slang_core.models.semantic import (
    AxisStatistics,
    Concept,
    SemanticSpace,
    SemanticVector,
    axis_statistics,
)


def test_statistics_distinguish_zero_missing_and_zero_weight() -> None:
    stats = axis_statistics(
        [
            (SemanticVector({"color": 0}), 1),
            (SemanticVector({"color": 1, "shape": 0.5}), 3),
            (SemanticVector({"absent": 1}), 0),
        ]
    )
    assert stats == {
        "color": AxisStatistics(0.75, 0.1875, 4, 1),
        "shape": AxisStatistics(0.5, 0, 3, 0.75),
    }
    assert axis_statistics([(SemanticVector({"color": 1}), 0)]) == {}
    with pytest.raises(ValueError):
        axis_statistics([(SemanticVector({}), -1)])


def test_distinct_properties_can_converge_at_a_coarser_level() -> None:
    space = SemanticSpace(
        [
            Concept("value", SemanticVector({})),
            Concept("left", SemanticVector({"value": 1})),
            Concept("right", SemanticVector({"value": 1})),
        ]
    )
    choices = [SemanticVector({"left": x, "right": 1 - x}) for x in (0, 1)]
    fine, coarse = [
        axis_statistics((space.project(v, depth), 1) for v in choices)
        for depth in (0, 1)
    ]
    assert fine["left"].variance == fine["right"].variance == 0.25
    assert coarse["value"].variance == 0
    assert coarse["value"].coverage == 1
