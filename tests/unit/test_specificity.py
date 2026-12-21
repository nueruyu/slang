from math import sqrt

import pytest
from slang_core.semantic import (
    Concept,
    LocalSemanticSpace,
    SemanticFit,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    hierarchy_specificity,
    match_rows,
    match_terms,
    vector_information,
)


def _axis(name: str, specificity: float | None, **parents: float) -> Concept:
    return Concept(name, SemanticVector(parents), specificity=specificity)


def test_zero_and_missing_axes_do_not_change_a_concept_match():
    terms = TurnProjections(
        SemanticSpace(
            [
                _axis("root", 0.2),
                _axis("a", 0.7, root=1),
                _axis("b", 0.8, root=1),
                _axis("query", 0.9, a=1, b=1),
                _axis("missing", 0.9, a=1),
                _axis("zero", 0.9, a=1, b=0),
            ]
        )
    )
    assert match_terms(terms, "query", "missing") == match_terms(terms, "query", "zero")


def test_automatic_specificity_counts_concepts_once_and_ignores_zero() -> None:
    space = SemanticSpace(
        [
            _axis("root", None),
            _axis("left", None, root=1),
            _axis("right", None, root=1),
            _axis("leaf", None, left=1, right=1, root=0),
        ]
    )
    branch = ((1 - 0.8**2) + (1 - sqrt(0.5))) / 2
    assert dict(space.weights) == pytest.approx(
        {
            "root": 0.1,
            "left": branch,
            "right": branch,
            "leaf": 0.494,
        }
    )


@pytest.mark.parametrize("value", [-1, 1.01, float("nan")])
def test_specificity_is_bounded(value: float) -> None:
    with pytest.raises(ValueError, match="Specificity"):
        _axis("invalid", value)


def test_child_is_deeper_than_every_parent_even_with_a_shortcut() -> None:
    graph = {
        "broad": set(),
        "narrow": {"broad"},
        "other": set(),
        "child": {"broad", "narrow", "other"},
        "sibling": {"other"},
    }
    weights = hierarchy_specificity(graph)
    assert weights["child"] == pytest.approx(((1 - 0.8**3) + (1 - sqrt(1 / 5))) / 2)
    assert all(weights[child] > weights[p] for child, ps in graph.items() for p in ps)
    assert weights["child"] > weights["sibling"]


def test_specificity_is_invariant_to_proportional_growth() -> None:
    graph = {"a": set(), "b": set(), "child": {"a"}}
    expanded = {**graph, **{f"instance_{key}": {key} for key in graph}}
    initial = hierarchy_specificity(graph)
    grown = hierarchy_specificity(expanded)
    assert initial["a"] == pytest.approx((0.2 + 1 - sqrt(2 / 3)) / 2)
    assert all(grown[key] == initial[key] for key in graph)
    assert hierarchy_specificity({"only": set()})["only"] == pytest.approx(0.1)


def test_implicit_identity_distinguishes_siblings_without_changing_projection() -> None:
    space = SemanticSpace(
        [
            _axis("parent", 0.3),
            _axis("a", None, parent=1),
            _axis("b", None, parent=1),
        ]
    )
    terms = TurnProjections(space)
    assert match_terms(terms, "a", "a").score == 1
    assert 0 < match_terms(terms, "a", "b").score < 1
    assert space.project_concept("a", 1).coordinates == {"parent": 1}


def test_shared_descendants_only_remove_matching_ancestors_per_pair() -> None:
    space = SemanticSpace(
        [
            _axis("root", 0.2),
            _axis("middle", 0.4, root=1),
            _axis("child", 0.8, middle=1),
            _axis("other", 0.6, root=1),
        ]
    )
    full = SemanticVector({"root": 1, "child": 1})
    parent = SemanticVector({"root": 1})
    conflict = SemanticVector({"root": 0, "child": 1})
    rows = [full, parent, conflict, SemanticVector({"root": 1, "other": 1})]
    assert vector_information(full, space.weights) == pytest.approx(0.8)
    fits = [SemanticFit.compare(row, full, space.weights) for row in rows]
    # An explicit zero conflicts with the requested root. Its activation
    # weight is one, while the two matching child values contribute two.
    conflict_weight = (0.2 + 2 * 0.8) / 3
    assert [fit.specificity for fit in fits] == pytest.approx(
        [0.8, 0.2, conflict_weight, 0.2]
    )

    # A second descendant can imply the same ancestor. Missing properties
    # still count in the denominator after removing the redundant request.
    expected = SemanticVector({"root": 1, "other": 1, "child": 1})
    local = LocalSemanticSpace.from_vectors(rows)
    batch = match_rows(local.encode(rows), local, expected, space.weights)
    scalar = [SemanticFit.compare(row, expected, space.weights).score for row in rows]
    assert scalar[0] == 0.5
    assert batch == pytest.approx(scalar)
