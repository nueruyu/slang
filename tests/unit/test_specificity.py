import pytest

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
    assert index.affinity("rich", "coarse") == 0.5
    assert index.affinity("coarse", "rich") == 0.5
    # The only common coordinate lies well below both individual peaks.
    assert index.affinity("other", "unrelated") == pytest.approx(0.02)


def test_conflicting_coordinate_is_not_hidden_by_one_perfect_match() -> None:
    space = SemanticSpace([_axis("a", 0.8), _axis("b", 0.8)])
    index = Specificity(space, {
        "both": (SemanticVector({"a": 1, "b": 1}),),
        "opposed": (SemanticVector({"a": 1, "b": 0}),),
        "missing": (SemanticVector({"a": 1}),),
    }, 0)
    assert index.affinity("both", "both") == pytest.approx(0.8)
    assert index.affinity("both", "opposed") == pytest.approx(0.4)
    assert index.affinity("both", "missing") == pytest.approx(0.8)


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
        assert Specificity(space, projections, levels).affinity("left", "right") == 0.6


def test_automatic_specificity_counts_concepts_once_and_ignores_zero() -> None:
    space = SemanticSpace([_axis("rare", None), _axis("common", None)])
    vectors = {
        name: (SemanticVector({"rare": int(name == "a"), "common": 1}),) * 3
        for name in ("a", "b", "c")
    }
    assert Specificity(space, vectors, 2).weights == {"rare": 1, "common": 0}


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
    assert index.affinity("it", "cat") == pytest.approx(0.1)
    assert index.direct_weight("it", "cat") == 0.1
    assert index.direct_weight("cat", "cat") == 0.9


def test_broad_coincidence_cannot_override_a_finer_conflict() -> None:
    space = SemanticSpace([_axis("fine", 1), _axis("broad", 0.5), _axis("other", 1)])
    index = Specificity(space, {
        "left": (SemanticVector({"fine": 1}), SemanticVector({"broad": 1})),
        "right": (SemanticVector({"fine": 0, "other": 1}), SemanticVector({"broad": 1})),
    }, 1)
    assert index.affinity("left", "right") == 0


def test_implicit_identity_aligns_with_a_property_at_a_different_depth() -> None:
    space = SemanticSpace([
        _axis("cat", 1, animal=1), _axis("animal", 0.5, entity=1), _axis("entity", 0.1),
    ])
    index = Specificity(space, {
        key: (space.concepts[key].vector,) for key in ("cat", "animal")
    }, 0)
    assert index.affinity("cat", "animal") == index.affinity("animal", "cat") == 0.5
    assert index.affinity("cat", "cat") == 1
