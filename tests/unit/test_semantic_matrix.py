import numpy as np
from slang_core.semantic import (
    Concept,
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    matching_errors,
    project_vectors,
)


def test_batch_projection_matches_sparse_projection() -> None:
    space = SemanticSpace(
        [
            Concept("root", SemanticVector({})),
            Concept("other", SemanticVector({})),
            Concept("middle", SemanticVector({"root": 0.5})),
            Concept("detail", SemanticVector({"middle": 1.0, "other": 0.5})),
        ]
    )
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


def test_local_matrix_preserves_missing_and_explicit_zero() -> None:
    a = SemanticVector({"object": 1.0, "known_zero": 0.0})
    b = SemanticVector({"location": 1.0})
    local = LocalSemanticSpace.from_vectors((a, b))
    rows = local.encode((a, b))
    assert local.decode(rows[0]) == a
    assert local.decode(rows[1]) == b


def test_matching_errors_preserve_unknowns() -> None:
    local = LocalSemanticSpace(("x", "y"))
    rows = local.encode(
        (
            SemanticVector({"x": 0.0, "y": 0.5}),
            SemanticVector({"y": 0.5}),
            SemanticVector({"x": 1.0, "y": 0.5}),
        )
    )
    target = local.encode((SemanticVector({"x": 0.0}),))

    np.testing.assert_allclose(matching_errors(rows, target)[:, 0], (0.0, 1.0, 1.0))


def test_single_weak_link_preserves_value_and_only_known_coordinates_add_mass():
    space = SemanticSpace(
        [
            Concept("broad", SemanticVector({})),
            Concept("low", SemanticVector({"broad": 0.25})),
            Concept("high", SemanticVector({"broad": 0.75})),
        ]
    )
    vectors = (
        SemanticVector({"low": 1}),
        SemanticVector({"low": 1, "high": 0}),
        SemanticVector({}),
    )
    expected = (
        SemanticVector({"broad": 1}),
        SemanticVector({"broad": 0.25}),
        SemanticVector({}),
    )
    assert tuple(space.project(v, 1) for v in vectors) == expected
    assert project_vectors(space, vectors, 1) == expected


def test_numeric_comparisons_accept_materialized_ids_and_qualified_values():
    from slang_core.semantic import Composition, SemanticFit, match_rows

    concepts = {key: Concept(key) for key in ("item", "axis", "value")}
    term = Composition({"item"}).modified("axis", "value").materialize(1)
    vector = term.meaning(concepts)
    assert SemanticFit.compare(vector, vector).score == 1
    local = LocalSemanticSpace.from_vectors([vector])
    rows = local.encode([vector])
    assert local.decode(rows[0]) == vector
    weights = SemanticSpace(list(concepts.values())).axis_weights(
        dict(vector.coordinates)
    )
    for importance in (None, weights):
        assert match_rows(rows, local, vector, importance).tolist() == [1]
        assert SemanticFit.compare(vector, vector, importance).score == 1
