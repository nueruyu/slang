import pytest
from slang_core.knowledge import concept_from_data
from slang_core.semantic import Composition, Concept, SemanticSpace


def world(*extra):
    return SemanticSpace(
        [
            Concept("object"),
            Concept("cup", {"object"}, scales={"object": 0.1}),
            Concept("color"),
            concept_from_data("red", {"labels": {"color": {"scale": 0.2}}}),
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
        "sample",
        {
            "labels": {
                "cup": {"scale": 0.25},
                "object": {"scale": 0.3},
                "color": 0.4,
            }
        },
    )
    space = world(term)
    assert space.relative_scale(term, "cup", "object") == 0.025
    assert space.relative_scale(term, "object") == 0.3
    assert space.relative_scale(term, "color") is None
    assert term.parent_links.coordinates == {"cup": 1, "object": 1, "color": 0.4}
    with pytest.raises(ValueError):
        space.relative_scale(term, "red")


def test_unknown_and_recursive_definitions_do_not_invent_a_scale():
    space = world(
        Concept("blue", {"color"}, attributes={"color": {"blue"}}),
        Concept("other", {"size"}),
    )
    assert space.relative_scale("blue", "color") is None
    assert space.relative_scale("other", "size") is None
    assert space.relative_scale("l", "size") == pytest.approx(1 / 3)
    assert space.relative_scale("named", "cup") == 0.2
    compound = Composition({"cup"}).modified("color", "blue")
    assert space.relative_scale(compound.materialize(0), "cup") is None


@pytest.mark.parametrize("scale", [0, -1, 2, None, True, float("nan")])
def test_invalid_scale_rejected(scale):
    with pytest.raises(ValueError):
        concept_from_data("bad", {"labels": {"parent": {"scale": scale}}})


def test_partition_rejects_conflicting_or_indirect_scales():
    for child in [
        Concept("child"),
        Concept("child", {"parent"}, scales={"parent": 0.5}),
    ]:
        with pytest.raises(ValueError, match="Partition"):
            SemanticSpace([Concept("parent", partition={"child"}), child])


def test_calibrated_label_covers_its_own_inherited_facts_once():
    space = world(
        Concept("narrow", {"cup"}, scales={"cup": 0.4}, attributes={"color": {"red"}}),
    )
    term = Composition({"narrow", "cup", "object"}).modified("color", "red")
    assert space.relative_scale(term.materialize(0), "cup") == 0.4


def test_no_joint_estimate_for_two_values_or_removal():
    space = world()
    two = Composition({"cup"}).modified("size", "s").modified("size", "l")
    removed = Composition({"named"}).modified("color", "red", "remove")
    assert space.relative_scale(two.materialize(0), "cup") is None
    assert space.relative_scale(removed.materialize(1), "named") is None
