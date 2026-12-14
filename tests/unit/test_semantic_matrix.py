import numpy as np
import pytest

from slang.semantics import (
    Axis,
    BackgroundEntry,
    BackgroundIndex,
    CompositionProjection,
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    fixed_axis_errors,
    matching_errors,
    project_vectors,
    symmetric_errors,
)


def test_batch_projection_matches_sparse_projection() -> None:
    space = SemanticSpace([
        Axis("root", "Root", SemanticVector({})),
        Axis("other", "Other", SemanticVector({})),
        Axis("middle", "Middle", SemanticVector({"root": 0.5})),
        Axis("detail", "Detail", SemanticVector({"middle": 1.0, "other": 0.5})),
    ])
    vectors = (
        SemanticVector({"detail": 0.8, "other": 0.2}),
        SemanticVector({"detail": 0.0}),
        SemanticVector({"middle": 0.5}),
        SemanticVector({}),
    )

    for depth in (0, 1, 2, 4):
        assert project_vectors(space, vectors, depth) == tuple(
            space.project(vector, depth) for vector in vectors
        )


def test_local_matrix_preserves_missing_and_order() -> None:
    a = SemanticVector({"object": 1.0, "known_zero": 0.0})
    b = SemanticVector({"location": 1.0})
    projection = CompositionProjection(
        left={"object": SemanticVector({"object": 1.0, "left_object": 1.0})},
        right={"location": SemanticVector({"location": 1.0, "right_location": 1.0})},
    )
    local = LocalSemanticSpace.from_vectors((a, b), projection)
    rows = local.encode((a, b))
    forward, backward = (
        local.decode(local.compose(rows[i : i + 1], rows[j : j + 1], projection)[0])
        for i, j in ((0, 1), (1, 0))
    )

    assert local.decode(rows[0]) == a
    assert local.decode(rows[1]) == b
    assert forward.coordinates["left_object"] == 1.0
    assert forward.coordinates["right_location"] == 1.0
    assert forward.coordinates["known_zero"] == 0.0
    assert "left_object" not in backward.coordinates
    assert "right_location" not in backward.coordinates


def test_matching_and_relation_errors_preserve_unknowns() -> None:
    local = LocalSemanticSpace(("x", "y"))
    rows = local.encode((
        SemanticVector({"x": 0.0, "y": 0.5}),
        SemanticVector({"y": 0.5}),
        SemanticVector({"x": 1.0, "y": 0.5}),
    ))
    target = local.encode((SemanticVector({"x": 0.0}),))

    np.testing.assert_allclose(matching_errors(rows, target)[:, 0], (0.0, 1.0, 1.0))
    np.testing.assert_allclose(symmetric_errors(rows, rows[:1])[:, 0], (0.0, 0.5, 0.5))
    np.testing.assert_allclose(fixed_axis_errors(rows, rows[:1])[:, 0], (0.0, 0.5, 0.5))
    assert local.quantized_key(rows[0], 4) != local.quantized_key(rows[1], 4)


def test_background_lookup_is_bounded_and_indexed() -> None:
    index = BackgroundIndex((
        BackgroundEntry("old", SemanticVector({"x": 1.0})),
        BackgroundEntry("other", SemanticVector({"unrelated": 1.0})),
        BackgroundEntry("recent", SemanticVector({"x": 0.0, "y": 1.0})),
    ))

    assert tuple(entry.id for entry in index.related(("x", "y"), 1)) == ("recent",)
    assert index.related(("missing",), 3) == ()
    with pytest.raises(ValueError, match="Duplicate background entry"):
        index.add(BackgroundEntry("recent", SemanticVector({"x": 1.0})))
