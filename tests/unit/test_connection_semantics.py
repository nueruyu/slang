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
                Concept("entity", specificity=0.1),
                Concept("physical", {"entity"}, specificity=0.3),
                Concept("mobile", {"entity"}, specificity=0.5),
                Concept("cup", {"physical", "mobile"}, specificity=0.8),
                Concept("coin", {"physical", "mobile"}, specificity=0.8),
                Concept("color"),
                Concept("red", {"color"}, specificity=0.7),
                Concept("blue", {"color"}, specificity=0.7),
            ]
        )
    )


def test_compiler_keeps_matching_label_specificity_and_inherited_evidence(projections):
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
    assert log_score(0, (exact,), 1) == pytest.approx(0.8)
    # The two independent paths win at physical and mobile, not entity.
    assert sibling.contribution == pytest.approx((0.3**2 + 0.5**2) / (2 * 0.8))
    assert sibling.affinity == pytest.approx(((0.3 / 0.8) ** 2 + (0.5 / 0.8) ** 2) / 2)
    assert 0 < sibling.contribution < exact.contribution


def test_ancestor_only_fully_matches_when_requested(projections):
    (broad,) = Comparison.connection(projections, "entity", "cup")
    (narrow,) = Comparison.connection(projections, "cup", "entity")
    assert broad.affinity == 1
    assert broad.contribution == pytest.approx(0.1)
    # Two paths reach the same entity, so each receives half its evidence.
    assert narrow.affinity == pytest.approx((0.1 / 0.8) ** 2 / 2)
    assert narrow.specificity == 0.8


def test_unspecified_color_and_different_color_are_distinct(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    (plain,) = Comparison.connection(projections, "cup", red)
    assert plain.affinity == 1
    assert plain.contribution == pytest.approx(0.8)
    (missing,) = Comparison.connection(projections, red, "cup")
    assert missing.affinity == pytest.approx(0.8 / (0.8 + 0.7))
    assert missing.contribution == pytest.approx(0.8 / 2)
    unknown = match_terms(projections, red, "cup")
    conflict = match_terms(projections, red, blue)
    assert unknown.agreement == 1
    assert unknown.coverage == pytest.approx(0.8 / (0.8 + 0.7))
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
    assert forward.specificity == pytest.approx(0.1)


def test_slot_importance_and_confidence_scale_the_shared_axis_once(projections):
    (match,) = Comparison.connection(projections, "cup", "coin", (("mobile", 0.25),))
    assert match.affinity == 1
    assert log_score(0, (match, match), 0.5) == pytest.approx(0.5 * 0.25 * 0.5)


def test_selected_axis_matches_its_descendant_in_both_orders(projections):
    for a, b in (("mobile", "cup"), ("cup", "mobile")):
        (match,) = Comparison.connection(projections, a, b, (("mobile", 1),))
        assert match.affinity == 1
        assert match.contribution == pytest.approx(0.5)


def test_attribute_values_preserve_the_request_direction(projections):
    broad = Composition({"cup"}).modified("color", "color")
    red = Composition({"cup"}).modified("color", "red")
    weight = projections.space.weights["color"]
    assert match_terms(projections, broad, red, "color").score == 1
    assert match_terms(projections, red, broad, "color").score == pytest.approx(
        (weight / 0.7) ** 2
    )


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
            Concept("room", {"physical"}, specificity=0.8),
        ]
    )
    terms = TurnProjections(space)
    (forward,) = Comparison.connection(terms, "cup", "room")
    (reverse,) = Comparison.connection(terms, "room", "cup")

    # The mobile path still matches at entity. Room asks only for physical.
    assert forward.affinity == pytest.approx(
        ((0.3 / 0.8) ** 2 + (0.1 / 0.8) ** 2 / 2) / 2
    )
    assert reverse.affinity == pytest.approx((0.3 / 0.8) ** 2)


def test_converging_paths_share_one_winner(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("other", {"entity"}, specificity=0.4),
            Concept("item", {"physical", "mobile", "color"}, specificity=0.9),
            Concept("peer", {"other", "color"}, specificity=0.9),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "item", "peer")
    # physical and mobile converge at entity. Color remains independent.
    assert match.contribution == pytest.approx(
        (0.1**2 + space.weights["color"] ** 2) / (3 * 0.9)
    )


def test_stronger_ancestor_beats_a_weak_fine_match():
    space = SemanticSpace(
        [
            Concept("root", specificity=0.3),
            Concept("fine", {"root"}, specificity=0.6),
            Concept("left", {"fine"}, specificity=0.9),
            Concept("right", SemanticVector({"fine": 0.1, "root": 1}), specificity=0.9),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    assert match.contribution == pytest.approx(max(0.6**2 * 0.1, 0.3**2) / 0.9)


def test_requested_attribute_can_match_at_an_intermediate_value(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("scarlet", {"red"}, specificity=0.9),
            Concept("crimson", {"red"}, specificity=0.9),
        ]
    )
    a, b = (Composition({"cup"}).modified("color", v) for v in ("scarlet", "crimson"))
    (match,) = Comparison.connection(TurnProjections(space), a, b, (("color", 1),))
    assert match.contribution == pytest.approx(0.7**2 / 0.9)


def test_adding_intermediate_ancestors_cannot_repeat_shared_evidence():
    def score(extra):
        space = SemanticSpace(
            [
                Concept("root", specificity=0.1),
                Concept("middle", {"root"}, specificity=0.2),
                Concept("shared", {"middle" if extra else "root"}, specificity=0.4),
                Concept("left", {"shared"}, specificity=0.8),
                Concept("right", {"shared"}, specificity=0.8),
            ]
        )
        (match,) = Comparison.connection(TurnProjections(space), "left", "right")
        return match.contribution

    assert score(False) == score(True) == pytest.approx(0.4**2 / 0.8)


def test_same_axis_depends_on_requested_specificity(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("room", {"physical"}, specificity=0.6),
            Concept("hall", {"physical"}, specificity=0.9),
        ]
    )
    terms = TurnProjections(space)
    for request, weight in [("physical", 0.3), ("room", 0.6), ("hall", 0.9)]:
        (match,) = Comparison.connection(terms, request, "cup")
        assert match.affinity == pytest.approx((0.3 / weight) ** 2)
        assert match.contribution == pytest.approx(0.3**2 / weight)
        (selected,) = Comparison.connection(terms, request, "cup", (("physical", 1),))
        assert selected.contribution == pytest.approx(0.3)


def test_relative_specificity_can_change_the_path_winner():
    space = SemanticSpace(
        [
            Concept("root", specificity=0.3),
            Concept("fine", {"root"}, specificity=0.6),
            Concept("left", {"fine"}, specificity=0.9),
            Concept("right", SemanticVector({"fine": 0.4, "root": 1}), specificity=0.9),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    # 0.4 * 0.6 loses to 0.3 linearly but wins after relative weighting.
    assert match.contribution == pytest.approx(0.4 * 0.6**2 / 0.9)


def test_zero_specificity_request_has_no_contribution():
    terms = TurnProjections(SemanticSpace([Concept("root", specificity=0)]))
    (match,) = Comparison.connection(terms, "root", "root")
    assert match.affinity == 1
    assert match.contribution == 0


def test_each_requested_feature_keeps_its_own_reference():
    space = SemanticSpace(
        [
            Concept("a", specificity=0.2),
            Concept("b", specificity=0.3),
            Concept("first", {"a"}, specificity=0.4),
            Concept("second", {"b"}, specificity=0.9),
            Concept("candidate", {"a", "b"}, specificity=1),
        ]
    )
    request = Composition({"first", "second"})
    (match,) = Comparison.connection(TurnProjections(space), request, "candidate")
    assert match.contribution == pytest.approx((0.2**2 / 0.4 + 0.3**2 / 0.9) / 2)


def test_custom_ancestor_weight_cannot_exceed_request_specificity():
    space = SemanticSpace(
        [
            Concept("root", specificity=0.8),
            Concept("left", {"root"}, specificity=0.4),
            Concept("right", {"root"}, specificity=0.9),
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
