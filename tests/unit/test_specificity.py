from math import sqrt

import pytest

from slang.semantic import (
    LocalSemanticSpace,
    SemanticFit,
    compare_vectors,
    hierarchy_specificity,
    match_rows,
)
from slang.semantics import Concept, SemanticSpace, SemanticVector, Specificity


def _axis(name: str, specificity: float | None, **parents: float) -> Concept:
    return Concept(name, SemanticVector(parents), specificity=specificity)


def test_lower_peak_sets_the_comparison_scale_on_each_side() -> None:
    space = SemanticSpace([_axis("fine", 0.9), _axis("middle", 0.5), _axis("broad", 0.1)])
    index = Specificity(space, {
        "rich": (SemanticVector({"fine": 1, "middle": 1}),),
        "coarse": (SemanticVector({"middle": 1}),),
        "other": (SemanticVector({"middle": 1, "broad": 1}),),
        "unrelated": (SemanticVector({"fine": 1, "broad": 1}),),
    }, 0)
    assert index.compare("rich", "coarse").specificity == 0.5
    assert index.compare("coarse", "rich").specificity == 0.5
    # The only common coordinate lies well below both individual peaks.
    fit = index.compare("other", "unrelated")
    assert fit.agreement == pytest.approx(2 * 0.1 / (0.6 + 1.0))
    assert fit.specificity == pytest.approx(0.1)


def test_omitted_and_zero_coordinates_have_the_same_affinity() -> None:
    space = SemanticSpace([_axis("a", 0.8), _axis("b", 0.8)])
    index = Specificity(space, {
        "both": (SemanticVector({"a": 1, "b": 1}),),
        "opposed": (SemanticVector({"a": 1, "b": 0}),),
        "missing": (SemanticVector({"a": 1}),),
    }, 0)
    assert index.affinity("both", "both") == 1
    assert index.affinity("both", "opposed") == index.affinity("both", "missing")
    assert index.affinity("both", "missing") == pytest.approx(2 / 3)


def test_projected_match_uses_its_own_peak_without_counting_ancestors_twice() -> None:
    space = SemanticSpace([
        _axis("left", 1, shared=1), _axis("right", 1, shared=1),
        _axis("shared", 0.6, parent=1), _axis("parent", 0.2, root=1), _axis("root", 0.1),
    ])
    projections = {
        name: tuple(space.project(SemanticVector({name: 1}), d) for d in range(5))
        for name in ("left", "right")
    }
    assert Specificity(space, projections, 0).affinity("left", "right") == 0
    for levels in (1, 2, 4):
        assert Specificity(space, projections, levels).compare("left", "right").specificity == 0.6


def test_automatic_specificity_counts_concepts_once_and_ignores_zero() -> None:
    space = SemanticSpace([
        _axis("root", None), _axis("left", None, root=1), _axis("right", None, root=1),
        _axis("leaf", None, left=1, right=1, root=0),
    ])
    vectors = {"leaf": (SemanticVector({"leaf": 1}),) * 3}
    for levels in (0, 2):
        branch = ((1 - 0.8**2) + (1 - sqrt(0.5))) / 2
        assert dict(Specificity(space, vectors, levels).weights) == pytest.approx({
            "root": 0.1, "left": branch, "right": branch, "leaf": 0.494,
        })


@pytest.mark.parametrize("value", [-1, 1.01, float("nan")])
def test_specificity_is_bounded(value: float) -> None:
    with pytest.raises(ValueError, match="Specificity"):
        _axis("invalid", value)


def test_generic_reference_only_shares_a_broad_property_with_a_specific_noun() -> None:
    space = SemanticSpace([_axis("entity", 0.1), _axis("feline", 0.9)])
    index = Specificity(space, {
        "it": (SemanticVector({"entity": 1}),),
        "cat": (SemanticVector({"entity": 1, "feline": 1}),),
    }, 0)
    assert index.affinity("it", "cat") == pytest.approx(2 * 0.1 / 1.1)
    assert index.compare("it", "cat").specificity == 0.1
    assert index.compare("cat", "cat").specificity == 0.5


def test_disjoint_sparse_profiles_can_share_a_broader_coordinate() -> None:
    space = SemanticSpace([_axis("fine", 1), _axis("broad", 0.5), _axis("other", 1)])
    index = Specificity(space, {
        "left": (SemanticVector({"fine": 1}), SemanticVector({"broad": 1})),
        "right": (SemanticVector({"fine": 0, "other": 1}), SemanticVector({"broad": 1})),
    }, 1)
    assert index.affinity("left", "right") == 1


def test_child_is_deeper_than_every_parent_even_with_a_shortcut() -> None:
    graph = {
        "broad": set(), "narrow": {"broad"}, "other": set(),
        "child": {"broad", "narrow", "other"}, "sibling": {"other"},
    }
    weights = hierarchy_specificity(graph)
    assert weights["child"] == pytest.approx(((1 - 0.8**3) + (1 - sqrt(1 / 5))) / 2)
    assert all(weights[child] > weights[p] for child, ps in graph.items() for p in ps)
    assert weights["child"] > weights["sibling"]


def test_implicit_identity_aligns_with_a_property_at_a_different_depth() -> None:
    space = SemanticSpace([
        _axis("cat", 1, animal=1), _axis("animal", 0.5, entity=1), _axis("entity", 0.1),
    ])
    index = Specificity(space, {
        key: (space.concepts[key].vector,) for key in ("cat", "animal")
    }, 0)
    assert index.compare("cat", "animal").specificity == index.compare("animal", "cat").specificity == 0.5
    assert index.affinity("cat", "cat") == 1


def test_specificity_is_invariant_to_proportional_growth() -> None:
    graph = {"a": set(), "b": set(), "child": {"a"}}
    expanded = {**graph, **{f"instance_{key}": {key} for key in graph}}
    initial = hierarchy_specificity(graph)
    grown = hierarchy_specificity(expanded)
    assert initial["a"] == pytest.approx((0.2 + 1 - sqrt(2 / 3)) / 2)
    assert all(grown[key] == initial[key] for key in graph)
    assert hierarchy_specificity({"only": set()})["only"] == pytest.approx(0.1)


def test_implicit_identity_distinguishes_siblings_without_changing_projection() -> None:
    space = SemanticSpace([
        _axis("parent", 0.3), _axis("a", None, parent=1), _axis("b", None, parent=1),
    ])
    profiles = {key: (space.concepts[key].vector,) for key in ("a", "b")}
    index = Specificity(space, profiles, 0)
    affinity, detail = index.compare_lexical(["a"], ["a", "b"])
    assert affinity[0, 0] == 1
    assert 0 < affinity[0, 1] < 1
    assert detail[0, 0] == pytest.approx(index.weights["a"])
    assert detail[0, 1] == pytest.approx(0.3)
    assert index.shared_evidence("a", "b") == (affinity[0, 1], detail[0, 1])
    assert space.project_concept("a", 1).coordinates == {"parent": 1}


def test_shared_descendants_only_remove_matching_ancestors_per_pair() -> None:
    space = SemanticSpace([
        _axis("root", 0.2), _axis("middle", 0.4, root=1),
        _axis("child", 0.8, middle=1), _axis("other", 0.6, root=1),
    ])
    index = Specificity(space, {}, 0)
    full = SemanticVector({"root": 1, "child": 1})
    parent = SemanticVector({"root": 1})
    conflict = SemanticVector({"root": 0, "child": 1})
    rows = [full, parent, conflict, SemanticVector({"root": 1, "other": 1})]
    scores, details = compare_vectors(rows, [full], index.weights)
    assert index.information(full) == pytest.approx(0.8)
    assert details[:, 0] == pytest.approx([0.8, 0.2, 0.8, 0.2])
    assert scores[0, 0] == 1
    assert scores[1, 0] == pytest.approx(2 * 0.2 / 1.2)
    assert 0 < scores[2, 0] < 1
    assert scores[3, 0] == pytest.approx(2 * 0.2 / 1.8)

    # A second descendant can imply the same ancestor. Missing properties
    # still count in the denominator after removing the redundant request.
    expected = SemanticVector({"root": 1, "other": 1, "child": 1})
    local = LocalSemanticSpace.from_vectors(rows)
    batch = match_rows(local.encode(rows), local, expected, index.weights)
    scalar = [SemanticFit.compare(row, expected, index.weights).score for row in rows]
    assert scalar[0] == 0.5
    assert batch == pytest.approx(scalar)
