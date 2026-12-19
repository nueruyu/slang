import numpy as np

from slang.semantics import (
    CompositionProjection,
    Concept,
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    matching_errors,
    project_vectors,
    symmetric_errors,
)


def test_batch_projection_matches_sparse_projection() -> None:
    space = SemanticSpace([
        Concept("root", SemanticVector({})),
        Concept("other", SemanticVector({})),
        Concept("middle", SemanticVector({"root": 0.5})),
        Concept("detail", SemanticVector({"middle": 1.0, "other": 0.5})),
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
        SemanticVector.weighted_mean((
            (local.transform((left,), projection.left)[0], 1),
            (local.transform((right,), projection.right)[0], 1),
        ))
        for left, right in ((a, b), (b, a))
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
    assert local.quantized_key(rows[0], 4) == local.quantized_key(rows[1], 4)


def test_single_weak_link_preserves_value_and_only_known_coordinates_add_mass():
    space = SemanticSpace([
        Concept("broad", SemanticVector({})),
        Concept("low", SemanticVector({"broad": 0.25})),
        Concept("high", SemanticVector({"broad": 0.75})),
    ])
    vectors = (SemanticVector({"low": 1}), SemanticVector({"low": 1, "high": 0}),
               SemanticVector({}))
    expected = (SemanticVector({"broad": 1}), SemanticVector({"broad": 0.25}),
                SemanticVector({}))
    assert tuple(space.project(v, 1) for v in vectors) == expected
    assert project_vectors(space, vectors, 1) == expected


def test_affinity_counts_one_sided_mass_and_ignores_inactive_axes():
    from slang.semantics import semantic_affinities

    local = LocalSemanticSpace(("first", "second"))
    rows = local.encode((
        SemanticVector({"first": 1, "second": 1}),
        SemanticVector({"first": 1}),
        SemanticVector({"first": 1, "second": 0}),
        SemanticVector({}),
        SemanticVector({"first": 0, "second": 0}),
    ))
    scores = semantic_affinities(rows, rows)
    np.testing.assert_allclose(scores[0], (1, 2 / 3, 2 / 3, 0, 0))
    np.testing.assert_allclose(scores, scores.T)
    assert scores[-1, -1] == 0



def test_weighted_affinity_matches_sparse_union_formula():
    from slang.semantic import compare_vectors

    weights = {"x": 0.7, "y": 0.3, "z": 0.4}
    vectors = (
        SemanticVector({"x": 0.4, "y": 1}),
        SemanticVector({"x": 0.6, "z": 0.2}),
        SemanticVector({"x": 0.6, "z": 0.2, "y": 0}),
        SemanticVector({}),
    )
    scores, details = compare_vectors(vectors, vectors, weights)
    np.testing.assert_array_equal(scores[1], scores[2])
    np.testing.assert_array_equal(details[1], details[2])
    for i, left in enumerate(vectors):
        for j, right in enumerate(vectors):
            a, b = left.coordinates, right.coordinates
            axes = a.keys() | b.keys()
            mass = sum(weights[k] * (a.get(k, 0) + b.get(k, 0)) for k in axes)
            delta = sum(weights[k] * abs(a.get(k, 0) - b.get(k, 0)) for k in axes)
            expected = 1 - delta / mass if mass else 0
            np.testing.assert_allclose(scores[i, j], expected, atol=1e-15)
