"""Scoring invariants on the same path used by the formation compiler."""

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
    assert log_score(0, (exact,), 1) == pytest.approx(
        ((1 - 0.2 * 0.5) + (1 - 0.1 * 0.25)) / 2
    )
    assert sibling.affinity == 1
    assert sibling.specificity == pytest.approx(((1 - 0.5) + (1 - 0.25)) / 2)
    assert 0 < sibling.contribution < exact.contribution


def test_ancestor_only_fully_matches_when_requested(projections):
    (broad,) = Comparison.connection(projections, "entity", "cup")
    (narrow,) = Comparison.connection(projections, "cup", "entity")
    assert broad.affinity == 1
    assert broad.contribution == 0
    # Two paths reach the same entity, so each receives half its evidence.
    assert narrow.affinity == 0.5


def test_unspecified_color_and_different_color_are_distinct(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    (plain,) = Comparison.connection(projections, "cup", red)
    assert plain.affinity == 1
    assert plain.contribution == pytest.approx((0.9 + 0.975) / 2)
    (missing,) = Comparison.connection(projections, red, "cup")
    assert missing.affinity == pytest.approx(2 / 3)
    assert missing.contribution == pytest.approx((0.9 + 0.975) / 3)
    unknown = match_terms(projections, red, "cup")
    conflict = match_terms(projections, red, blue)
    assert unknown.agreement == 1
    assert unknown.coverage == pytest.approx(2 / 3)
    assert conflict.coverage == 1
    assert conflict.agreement == pytest.approx(unknown.score)
    (different,) = Comparison.connection(projections, red, blue)
    assert 0 < different.affinity < 1
    (color,) = Comparison.connection(projections, red, blue, (("color", 1),))
    assert color.affinity == 0


def test_direction_uses_only_requested_features(projections):
    broad = Composition({"entity"})
    detailed = Composition({"entity", "color"})
    (forward,) = Comparison.connection(projections, broad, detailed)
    (reverse,) = Comparison.connection(projections, detailed, broad)
    assert forward.affinity == 1
    assert 0 < reverse.affinity < 1
    assert forward.contribution == 0


def test_slot_importance_and_confidence_scale_the_shared_axis_once(projections):
    (match,) = Comparison.connection(projections, "cup", "coin", (("entity", 0.25),))
    assert match.affinity == 1
    assert log_score(0, (match, match), 0.5) == pytest.approx(
        0.5 * 0.25 * (0.5 + 0.75) / 2
    )


def test_selected_axis_matches_its_descendant_in_both_orders(projections):
    for a, b in (("mobile", "cup"), ("cup", "mobile")):
        (match,) = Comparison.connection(projections, a, b, (("mobile", 1),))
        assert match.affinity == 1
        assert match.specificity == 0


def test_attribute_values_preserve_the_request_direction(projections):
    broad = Composition({"cup"}).modified("color", "color")
    red = Composition({"cup"}).modified("color", "red")
    assert match_terms(projections, broad, red, "color").score == 1
    assert match_terms(projections, red, broad, "color").score == 1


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

    # The mobile path still matches at entity. Room asks only for physical.
    assert forward.affinity == pytest.approx((1 + 0.5) / 2)
    assert reverse.affinity == 1
    assert reverse.contribution == 0.5
    assert forward.contribution == 0.25


def test_converging_paths_share_one_winner(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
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
    # physical and mobile converge at entity. Color remains independent.
    assert match.affinity == pytest.approx((0.5 + 0.5 + 1) / 3)
    assert match.contribution == 0


def test_stronger_ancestor_beats_a_weak_fine_match():
    space = SemanticSpace(
        [
            Concept("domain"),
            Concept("root", {"domain"}, scales={"domain": 0.8}),
            Concept("fine", {"root"}, scales={"root": 0.25}),
            Concept("left", {"fine"}, scales={"fine": 0.5}),
            Concept("right", SemanticVector({"fine": 0.1, "root": 1})),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    assert match.contribution == pytest.approx(max(0.1 * 0.8, 0.2))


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
    assert match.contribution == pytest.approx(0.8)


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

    assert score(False) == score(True) == pytest.approx(0.75)


def test_shared_level_uses_only_the_path_above_the_match(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("room", {"physical"}, scales={"physical": 0.4}),
            Concept("hall", {"physical"}, scales={"physical": 0.1}),
        ]
    )
    terms = TurnProjections(space)
    for request in ("physical", "room", "hall"):
        (match,) = Comparison.connection(terms, request, "cup")
        assert match.affinity == 1
        assert match.contribution == 0.5
        (selected,) = Comparison.connection(terms, request, "cup", (("physical", 1),))
        assert selected.affinity == 1
        assert selected.contribution == 0


def test_relative_scale_can_change_the_path_winner():
    space = SemanticSpace(
        [
            Concept("domain"),
            Concept("root", {"domain"}, scales={"domain": 0.8}),
            Concept("fine", {"root"}, scales={"root": 0.25}),
            Concept("left", {"fine"}, scales={"fine": 0.5}),
            Concept("right", SemanticVector({"fine": 0.4, "root": 1})),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    # Both factors must come from fine when it wins.
    assert match.affinity == 0.4
    assert match.specificity == pytest.approx(0.8)
    assert match.contribution == pytest.approx(0.4 * 0.8)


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
    assert match.contribution == pytest.approx((0.4 + 0.3) / 2)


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
    assert match.contribution == pytest.approx(0.4)


def test_redundant_dimension_cannot_turn_a_value_conflict_into_a_match(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    repeated = blue.modified("color", "color")
    for a, b in ((red, repeated), (repeated, red)):
        assert match_terms(projections, a, b, "color").score == 0
        assert match_terms(projections, a, b) == match_terms(projections, red, blue)
