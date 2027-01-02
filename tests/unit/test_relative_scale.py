import pytest
from slang_core.implementations.data import concept_from_data
from slang_core.models.common import NEGATED
from slang_core.models.semantic import Composition, Concept, SemanticSpace


def world(*extra):
    return SemanticSpace(
        [
            Concept("object", scale=0.1),
            Concept("cup", {"object"}),
            concept_from_data("color", {"labels": [], "scale": 0.2}),
            concept_from_data("red", {"labels": ["color"]}),
            concept_from_data("size", {"labels": [], "partition": ["s", "m", "l"]}),
            *(Concept(k, {"size"}) for k in "sml"),
            Concept("named", {"cup"}, attributes={"color": {"red"}}),
            *extra,
        ]
    )


def test_static_and_materialized_constraints_share_one_derivation():
    space = world()
    red = Composition({"cup"}).modified("color", "red")
    for term in ("named", red.materialize(0)):
        assert space.relative_scale(term, "cup") == 0.2
        assert space.relative_scale(term, "cup", "object") == pytest.approx(0.02)
    large = red.modified("size", "l").materialize(1)
    assert space.relative_scale(large, "cup") == pytest.approx(0.2 / 3)
    inherited = Composition({"named"}).modified("color", "red").modified("size", "l")
    assert space.relative_scale(inherited.materialize(2), "named") == pytest.approx(
        1 / 3
    )


def test_distinct_paths_and_activation_have_separate_meanings():
    term = concept_from_data(
        "sample", {"labels": {"cup": 1, "object": 1, "color": 0.4}}
    )
    space = world(term)
    assert space.relative_scale(term, "object") == 0.1
    assert space.relative_scale(term, "color") == 0.2
    assert term.parent_links.coordinates == {"cup": 1, "object": 1, "color": 0.4}
    with pytest.raises(ValueError):
        space.relative_scale(term, "red")


def test_unknown_and_recursive_definitions_do_not_invent_a_scale():
    space = world(
        Concept("unknown"),
        Concept("blue", {"unknown"}, attributes={"unknown": {"blue"}}),
        Concept("other", {"size"}),
    )
    assert space.relative_scale("blue", "unknown") is None
    assert space.relative_scale("other", "size") is None
    assert space.relative_scale("l", "size") == pytest.approx(1 / 3)
    assert space.relative_scale("named", "cup") == 0.2
    compound = Composition({"cup"}).modified("unknown", "blue")
    assert space.relative_scale(compound.materialize(0), "cup") is None


@pytest.mark.parametrize("scale", [0, -1, 2, None, True, float("nan")])
def test_invalid_scale_rejected(scale):
    with pytest.raises(ValueError):
        concept_from_data("bad", {"labels": [], "scale": scale})


def test_partition_rejects_conflicting_or_indirect_scales():
    with pytest.raises(ValueError, match="Partition"):
        Concept("parent", scale=0.5, partition={"child"})
    with pytest.raises(ValueError, match="Partition"):
        SemanticSpace([Concept("parent", partition={"child"}), Concept("child")])


def test_child_link_cannot_override_parent_scale():
    with pytest.raises(ValueError):
        concept_from_data("child", {"labels": {"parent": {"scale": 0.5}}})


def test_named_and_dynamic_siblings_use_the_same_parent():
    space = world(Concept("vessel", {"object"}))
    for child in ("cup", "vessel", Composition({"object"}).materialize(0)):
        assert space.relative_scale(child, "object") == 0.1


def test_calibrated_label_covers_its_own_inherited_facts_once():
    space = world(
        Concept("narrow", {"cup"}, attributes={"color": {"red"}}),
    )
    term = Composition({"narrow", "cup", "object"}).modified("color", "red")
    assert space.relative_scale(term.materialize(0), "cup") == 0.2


def test_no_joint_estimate_for_two_values_or_removal():
    space = world()
    two = Composition({"cup"}).modified("size", "s").modified("size", "l")
    removed = Composition({"named"}).modified("color", "red", NEGATED)
    assert space.relative_scale(two.materialize(0), "cup") is None
    assert space.relative_scale(removed.materialize(1), "named") is None
