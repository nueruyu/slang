from math import log2

import pytest
from slang_core.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    match_terms,
)
from slang_language import load_knowledge


@pytest.fixture
def terms():
    return TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.005}),
                Concept("axis"),
                Concept("a", {"axis"}, scales={"axis": 0.1}),
                Concept("b", {"axis"}, scales={"axis": 0.1}),
                Concept("named", {"object"}, attributes={"axis": {"a"}}),
                Concept(
                    "declared",
                    {"object"},
                    attributes={"axis": {"a"}},
                    scales={"object": 0.1},
                ),
                Concept(
                    "narrow",
                    {"object"},
                    attributes={"axis": {"a"}},
                    scales={"object": 0.05},
                ),
            ]
        )
    )


A = Composition({"object"}).modified("axis", "a")
B = Composition({"object"}).modified("axis", "b")
BASE = -log2(0.005)
VALUE = -log2(0.1)


@pytest.mark.parametrize("term", [A, "named", "declared"])
def test_missing_and_conflicting_values(terms, term):
    forward = match_terms(terms, "object", term)
    reverse = match_terms(terms, term, "object")
    conflict = match_terms(terms, term, B)
    assert forward.score == 1
    assert forward.contribution == pytest.approx(BASE / (BASE + VALUE))
    assert reverse.contribution == pytest.approx(forward.contribution)
    assert reverse.agreement == 1
    assert reverse.coverage == pytest.approx(BASE / (BASE + VALUE))
    assert conflict.coverage == 1
    assert conflict.contribution == pytest.approx(BASE / (BASE + 2 * VALUE))
    assert match_terms(terms, term, A).contribution == 1
    assert match_terms(terms, term, B, "axis").contribution == 0
    assert match_terms(terms, term, B, "root").contribution == 1


def test_residual(terms):
    assert match_terms(terms, "narrow", A).contribution == pytest.approx(
        (BASE + VALUE) / (BASE + VALUE + 1)
    )


@pytest.mark.parametrize(
    "dataset", ["datasets/spatial-world", "examples/minimal-world/knowledge.json"]
)
def test_self_agreement(dataset):
    space = load_knowledge(dataset).space
    projections = TurnProjections(space)
    for key in space.concepts:
        assert match_terms(projections, key, key).score == 1


def test_redundant_inheritance_and_unrelated_growth():
    for labels in [{"mid"}, {"mid", "root"}]:
        space = SemanticSpace(
            [
                Concept("root"),
                Concept("mid", {"root"}, scales={"root": 0.25}),
                Concept("child", labels, scales={"mid": 0.5}),
                Concept("extra"),
            ]
        )
        assert match_terms(
            TurnProjections(space), "mid", "child"
        ).contribution == pytest.approx(2 / 3)


def test_selected_axis_retains_its_own_information_without_other_branches():
    projections = TurnProjections(load_knowledge("datasets/spatial-world").space)
    spatial = -log2(0.2)
    movable = -log2(0.5 * 0.01)
    location = -log2(0.5 * 0.05)
    fit = match_terms(projections, "at", "cup", "spatial")
    assert fit.score == pytest.approx(spatial / (spatial + location))
    assert fit.contribution == pytest.approx(spatial / (spatial + location + movable))
    for axis in ("cup", "spatial"):
        assert match_terms(projections, axis, axis, axis).contribution == 1
    red = Composition({"cup"}).modified("color_value", "red")
    assert match_terms(projections, "cup", red, "cup").contribution == 1


def test_inherited_strength_follows_each_link_and_keeps_the_strongest_path():
    space = SemanticSpace(
        [
            Concept("root"),
            Concept("weak", SemanticVector({"root": 0.1}), scales={"root": 0.5}),
            Concept("other", SemanticVector({"root": 0.5})),
            Concept("child", SemanticVector({"weak": 0.8, "other": 0.25})),
            Concept("leaf", {"weak"}),
        ]
    )
    concepts = space.concepts
    assert concepts["leaf"].meaning(concepts).coordinates["root"] == 0.1
    assert concepts["child"].meaning(concepts).coordinates["root"] == 0.125
    terms = TurnProjections(space)
    assert match_terms(terms, "leaf", "weak").contribution == 1
    assert match_terms(terms, "child", "weak").score == 1
    assert match_terms(terms, "weak", "child").score == pytest.approx(0.8)


def test_unscaled_value_is_observed_even_beside_calibrated_information():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.5}),
                Concept("axis"),
                Concept("a", {"axis"}),
                Concept("b", {"axis"}),
            ]
        )
    )
    exact = match_terms(terms, A, A)
    missing = match_terms(terms, A, "object")
    conflict = match_terms(terms, A, B)
    assert exact.score == exact.contribution == 1
    assert missing.agreement == 1
    assert 0 < missing.coverage < 1
    assert conflict.coverage == 1
    assert 0 < conflict.agreement < 1
    assert conflict.contribution < exact.contribution
    assert match_terms(terms, A, B, "axis").score == 0
    assert match_terms(terms, A, A, "axis").contribution == 0
    assert match_terms(terms, "object", A).score == 1


def test_redundant_value_path_does_not_charge_a_named_constraint_twice():
    space = SemanticSpace(
        [
            Concept("root"),
            Concept("object", {"root"}, scales={"root": 0.5}),
            Concept("axis"),
            Concept("mid", {"axis"}, scales={"axis": 0.5}),
            Concept("a", {"mid", "axis"}, scales={"mid": 0.5, "axis": 0.25}),
            Concept(
                "named", {"object"}, attributes={"axis": {"a"}}, scales={"object": 0.25}
            ),
        ]
    )
    redundant = A.modified("axis", "mid")
    for term in (A, redundant):
        assert space.relative_scale(term.materialize(1), "object") == 0.25
    terms = TurnProjections(space)
    for left, right in ((A, "named"), ("named", A)):
        assert match_terms(terms, left, right).contribution == 1


def test_self_binding_matches_a_bound_value_once_and_only_on_its_axis():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.5}),
                Concept("axis"),
                Concept(
                    "a", {"axis"}, attributes={"axis": {"a"}}, scales={"axis": 0.25}
                ),
                Concept("other"),
            ]
        )
    )
    assert match_terms(terms, "a", A).score == 1
    assert match_terms(terms, A, "a").score == pytest.approx(2 / 3)
    assert match_terms(terms, A, "a", "axis").score == 1
    assert (
        match_terms(terms, "a", Composition({"object"}).modified("other", "a")).score
        == 0
    )
    assert match_terms(terms, "a", A).contribution == pytest.approx(2 / 3)


def test_standalone_color_matches_the_same_inherited_color_in_a_compound():
    terms = TurnProjections(load_knowledge("datasets/spatial-world").space)
    red = Composition({"cup"}).modified("color_value", "red")
    blue = Composition({"cup"}).modified("color_value", "blue")
    assert match_terms(terms, "red", red).contribution > 0
    assert match_terms(terms, "red", blue).contribution == 0
    assert match_terms(terms, "red", red, "color_value").score == 1


def test_unscaled_value_cannot_gain_weight_by_subdividing_a_calibrated_path():
    def compare(scales):
        terms = TurnProjections(
            SemanticSpace(
                [
                    Concept("root"),
                    Concept("middle", {"root"}, scales={"root": 0.5}),
                    Concept("object", set(scales), scales=scales),
                    Concept("axis"),
                    Concept("a", {"axis"}),
                    Concept("b", {"axis"}),
                ]
            )
        )
        return match_terms(terms, A, B)

    assert compare({"root": 0.25}) == compare({"middle": 0.5})


def test_independent_paths_remain_ambiguous_for_scale_derivation():
    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis"),
            Concept("left", {"axis"}, scales={"axis": 0.5}),
            Concept("right", {"axis"}, scales={"axis": 0.25}),
            Concept("a", {"left", "right"}, scales={"left": 0.25, "right": 0.5}),
        ]
    )
    assert space.relative_scale(A.materialize(1), "object") is None
