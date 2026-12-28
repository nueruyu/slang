"""Scoring invariants on the same path used by the formation compiler."""

from math import log2

import pytest
from slang_core.inference import interpret
from slang_core.inference.slots import Formation, Occurrence
from slang_core.relational import Shape, Slot
from slang_core.scoring import Comparison, log_score
from slang_core.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    match_terms,
)

# The mobile path carries more information than the physical path.
INHERITED = -log2(0.25)
DETAIL = -log2(0.1)
CUP = INHERITED + DETAIL
COLOR = -log2(0.2)


@pytest.fixture
def projections():
    return TurnProjections(
        SemanticSpace(
            [
                Concept("entity"),
                Concept("physical", {"entity"}, scales={"entity": 0.5}),
                Concept("mobile", {"entity"}, scales={"entity": 0.25}),
                Concept(
                    "cup",
                    {"physical", "mobile"},
                    scales={"physical": 0.2, "mobile": 0.1},
                ),
                Concept(
                    "coin",
                    {"physical", "mobile"},
                    scales={"physical": 0.2, "mobile": 0.1},
                ),
                Concept("color"),
                Concept("red", {"color"}, scales={"color": 0.2}),
                Concept("blue", {"color"}, scales={"color": 0.2}),
            ]
        )
    )


def test_compiler_keeps_requested_resolution_and_inherited_evidence(projections):
    point = Shape("point")
    pair = Shape("pair", declared_slots=(Slot("adjacent", "point"),))
    space = projections.space

    def compiled(other):
        child = Formation(Occurrence(1, space.concepts[other], point), (), point)
        tree = Formation(Occurrence(0, space.concepts["cup"], pair), (child,), pair)
        (comparison,) = interpret(tree, space).comparisons
        return comparison

    exact, sibling = compiled("cup"), compiled("coin")
    assert exact.affinity == 1
    assert log_score(0, (exact,), 1) == 1
    assert sibling.affinity == pytest.approx(INHERITED / CUP)
    assert sibling.specificity == pytest.approx(CUP / (CUP + DETAIL))
    assert 0 < sibling.contribution < exact.contribution


def test_ancestor_only_fully_matches_when_requested(projections):
    (broad,) = Comparison.connection(projections, "entity", "cup")
    (narrow,) = Comparison.connection(projections, "cup", "entity")
    assert broad.affinity == 1
    assert broad.contribution == 0
    assert narrow.affinity == 0


def test_unspecified_color_and_different_color_are_distinct(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    (plain,) = Comparison.connection(projections, "cup", red)
    assert plain.affinity == 1
    assert plain.contribution == pytest.approx(CUP / (CUP + COLOR))
    (missing,) = Comparison.connection(projections, red, "cup")
    assert missing.affinity == pytest.approx(CUP / (CUP + COLOR))
    assert missing.contribution == pytest.approx(CUP / (CUP + COLOR))
    unknown = match_terms(projections, red, "cup")
    conflict = match_terms(projections, red, blue)
    assert unknown.score == pytest.approx(CUP / (CUP + COLOR))
    assert conflict.score == pytest.approx((CUP - COLOR) / (CUP + COLOR))
    (different,) = Comparison.connection(projections, red, blue)
    assert different.affinity < missing.affinity
    assert different.specificity == 1
    assert different.contribution == pytest.approx((CUP - COLOR) / (CUP + COLOR))
    (color,) = Comparison.connection(projections, red, blue, (("color", 1),))
    assert color.affinity == -1
    assert log_score(0, (color,), 0.5) == -0.5


def test_direction_uses_only_requested_features(projections):
    broad = Composition({"physical"})
    detailed = Composition({"physical", "mobile"})
    (forward,) = Comparison.connection(projections, broad, detailed)
    (reverse,) = Comparison.connection(projections, detailed, broad)
    assert forward.affinity == 1
    assert reverse.affinity == pytest.approx(1 / 2)
    assert forward.contribution == reverse.contribution == pytest.approx(1 / 2)


def test_slot_importance_and_confidence_scale_the_shared_axis_once(projections):
    (match,) = Comparison.connection(projections, "cup", "coin", (("entity", 0.25),))
    assert match.affinity == pytest.approx(INHERITED / CUP)
    assert log_score(0, (match, match), 0.5) == pytest.approx(
        0.5 * 0.25 * INHERITED / (CUP + DETAIL)
    )


def test_selected_axis_matches_its_descendant_in_both_orders(projections):
    axis = (("mobile", 1),)
    (broad,) = Comparison.connection(projections, "mobile", "cup", axis)
    (narrow,) = Comparison.connection(projections, "cup", "mobile", axis)
    shared = 2 / (2 - log2(0.1))
    assert broad.affinity == 1
    assert narrow.affinity == pytest.approx(shared)
    assert broad.contribution == narrow.contribution == pytest.approx(shared)


def test_attribute_values_preserve_the_request_direction(projections):
    broad = Composition({"cup"}).modified("color", "color")
    red = Composition({"cup"}).modified("color", "red")
    assert match_terms(projections, broad, red, "color").score == 1
    assert match_terms(projections, red, broad, "color").score == 0


def test_forwarding_does_not_suppress_other_slot_evidence(projections):
    point = Shape("point")
    pair = Shape(
        "pair", declared_slots=(Slot("a", "point"), Slot("b", "point")), result=0
    )
    space = projections.space
    children = tuple(
        Formation(Occurrence(i, space.concepts[key], point), (), point)
        for i, key in enumerate(("cup", "coin"), start=1)
    )
    tree = Formation(Occurrence(0, space.concepts["cup"], pair), children, pair)
    (match,) = interpret(tree, space).comparisons
    assert match.right == "coin"


def test_only_request_levels_and_axes_set_the_denominator(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("room", {"physical"}, scales={"physical": 0.3}),
        ]
    )
    terms = TurnProjections(space)
    (forward,) = Comparison.connection(terms, "cup", "room")
    (reverse,) = Comparison.connection(terms, "room", "cup")

    room = 1 - log2(0.3)
    assert forward.affinity == pytest.approx(1 / CUP)
    assert reverse.affinity == pytest.approx(1 / room)
    assert reverse.contribution == pytest.approx(1 / (CUP + room - 1))
    assert forward.contribution == pytest.approx(reverse.contribution)


def test_converging_paths_count_the_shared_link_once(projections):
    space = SemanticSpace(
        [
            Concept("domain"),
            Concept("entity", {"domain"}, scales={"domain": 0.5}),
            *(c for c in projections.space.concepts.values() if c.id != "entity"),
            Concept("other", {"entity"}),
            Concept(
                "item",
                {"physical", "mobile", "color"},
                scales={"physical": 0.2, "mobile": 0.1, "color": 0.4},
            ),
            Concept("peer", {"other", "color"}),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "item", "peer")
    # Both paths reach the same one-bit entity refinement.
    assert match.affinity == pytest.approx(1 / (1 + CUP))
    assert match.contribution == match.affinity


@pytest.mark.parametrize("strength", [0.1, 0.4])
def test_weak_fine_match_preserves_stronger_ancestor(strength):
    space = SemanticSpace(
        [
            Concept("domain"),
            Concept("root", {"domain"}, scales={"domain": 0.8}),
            Concept("fine", {"root"}, scales={"root": 0.25}),
            Concept("left", {"fine"}, scales={"fine": 0.5}),
            Concept("right", SemanticVector({"fine": strength, "root": 1})),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    base = -log2(0.8)
    assert match.affinity == pytest.approx(
        max(base, strength * (base + 2)) / (base + 2 + 1)
    )
    assert match.specificity == 1
    assert match.contribution == match.affinity


def test_requested_attribute_can_match_at_an_intermediate_value(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("scarlet", {"red"}, scales={"red": 0.3}),
            Concept("crimson", {"red"}, scales={"red": 0.3}),
        ]
    )
    a, b = (Composition({"cup"}).modified("color", v) for v in ("scarlet", "crimson"))
    (match,) = Comparison.connection(TurnProjections(space), a, b, (("color", 1),))
    assert match.contribution == pytest.approx(
        (COLOR + log2(0.3)) / (COLOR - log2(0.3))
    )


def test_adding_intermediate_ancestors_cannot_repeat_shared_evidence():
    def score(extra):
        space = SemanticSpace(
            [
                Concept("root"),
                Concept("middle", {"root"}, scales={"root": 0.5}),
                Concept("shared", {"middle"}, scales={"middle": 0.5})
                if extra
                else Concept("shared", {"root"}, scales={"root": 0.25}),
                Concept("left", {"shared"}, scales={"shared": 0.4}),
                Concept("right", {"shared"}, scales={"shared": 0.4}),
            ]
        )
        (match,) = Comparison.connection(TurnProjections(space), "left", "right")
        return match.contribution

    assert score(False) == score(True) == pytest.approx(2 / (2 - 2 * log2(0.4)))


def test_selected_axis_excludes_other_refinements(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("room", {"physical"}, scales={"physical": 0.4}),
            Concept("hall", {"physical"}, scales={"physical": 0.1}),
        ]
    )
    terms = TurnProjections(space)
    for request, scale in (("physical", 1), ("room", 0.4), ("hall", 0.1)):
        (match,) = Comparison.connection(terms, request, "cup")
        assert match.affinity == pytest.approx(1 / (1 - log2(scale)))
        assert match.contribution == pytest.approx(1 / (CUP - log2(scale)))
        (selected,) = Comparison.connection(terms, request, "cup", (("physical", 1),))
        assert selected.affinity == match.affinity
        assert selected.contribution == pytest.approx(1 / (1 - log2(scale * 0.2)))


def test_zero_importance_has_no_contribution():
    terms = TurnProjections(SemanticSpace([Concept("root")]))
    (match,) = Comparison.connection(terms, "root", "root", (("root", 0),))
    assert match.affinity == 1
    assert match.contribution == 0


def test_each_requested_feature_keeps_its_own_reference():
    space = SemanticSpace(
        [
            Concept("domain"),
            Concept("a", {"domain"}, scales={"domain": 0.6}),
            Concept("b", {"domain"}, scales={"domain": 0.7}),
            Concept("first", {"a"}, scales={"a": 0.4}),
            Concept("second", {"b"}, scales={"b": 0.3}),
            Concept("candidate", {"a", "b"}),
        ]
    )
    request = Composition({"first", "second"})
    (match,) = Comparison.connection(TurnProjections(space), request, "candidate")
    assert match.contribution == pytest.approx(
        max(-log2(0.6), -log2(0.7)) / max(-log2(0.6 * 0.4), -log2(0.7 * 0.3))
    )


def test_candidate_needs_no_scale_to_supply_an_ancestor():
    space = SemanticSpace(
        [
            Concept("domain"),
            Concept("root", {"domain"}, scales={"domain": 0.6}),
            Concept("left", {"root"}, scales={"root": 0.2}),
            Concept("right", {"root"}),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    assert match.contribution == pytest.approx(log2(0.6) / log2(0.6 * 0.2))


def test_redundant_dimension_cannot_turn_a_value_conflict_into_a_match(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    repeated = blue.modified("color", "color")
    for a, b in ((red, repeated), (repeated, red)):
        assert match_terms(projections, a, b, "color").score == -1
        assert match_terms(projections, a, b) == match_terms(projections, red, blue)
