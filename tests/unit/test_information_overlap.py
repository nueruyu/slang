from math import log2

import pytest
from slang_core.semantic import (
    Composition,
    Concept,
    SemanticSpace,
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
