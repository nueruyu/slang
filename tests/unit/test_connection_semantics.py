"""Scoring invariants on the same path used by the formation compiler."""

import pytest
from slang_core.inference import interpret
from slang_core.inference.slots import Formation, Occurrence
from slang_core.relational import Shape, Slot
from slang_core.scoring import Comparison, log_score
from slang_core.semantic import Composition, Concept, SemanticSpace, TurnProjections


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
    # Both paths to entity supply a single observation.
    inherited = (0.3 + 0.5) / 2 + 0.1
    assert sibling.affinity == pytest.approx(inherited / (0.8 + inherited))
    assert sibling.specificity == pytest.approx((0.3 + 0.5) / 2)
    assert 0 < sibling.contribution < exact.contribution


def test_resolution_matches_explicit_ancestor_in_both_orders(projections):
    for request, candidate in (("entity", "cup"), ("cup", "entity")):
        (match,) = Comparison.connection(projections, request, candidate)
        assert match.affinity == 1
        assert log_score(0, (match,), 1) == pytest.approx(0.1)


def test_unspecified_color_and_different_color_are_distinct(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    for left, right in (("cup", red), (red, "cup")):
        (match,) = Comparison.connection(projections, left, right)
        assert match.affinity == 1
        assert log_score(0, (match,), 1) == pytest.approx(0.8)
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


def test_attribute_values_use_the_coarser_resolution(projections):
    broad = Composition({"cup"}).modified("color", "color")
    red = Composition({"cup"}).modified("color", "red")
    for a, b in ((broad, red), (red, broad)):
        (match,) = Comparison.connection(projections, a, b, (("color", 1),))
        assert match.affinity == 1
        assert match.specificity == projections.space.weights["color"]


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

    # Label agreement is zero, entity agreement is complete. At the
    # intermediate level only the cup request also asks for mobility.
    middle = (0.3 + 0.5) / 2
    fraction = 0.3 / (0.3 + 0.5)
    assert forward.affinity == pytest.approx(
        (middle * fraction + 0.1) / (0.8 + middle + 0.1)
    )
    assert reverse.affinity == pytest.approx((0.3 + 0.1) / (0.8 + 0.3 + 0.1))
