"""Scoring invariants on the same path used by the formation compiler."""

from math import log2

import pytest
from slang_core.inference import interpret
from slang_core.models.possibility import log_score
from slang_core.models.relational import Shape, Slot
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import (
    Comparison,
    Composition,
    Concept,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    match_terms,
)

# The mobile path carries more information than the physical path.
INHERITED = -log2(0.5)
DETAIL = -log2(0.1)
CUP = INHERITED + DETAIL
COLOR = -log2(0.2)


@pytest.fixture
def projections():
    return TurnProjections(
        SemanticSpace(
            [
                Concept("entity", scale=0.5),
                Concept("physical", {"entity"}, scale=0.2),
                Concept("mobile", {"entity"}, scale=0.1),
                Concept(
                    "cup",
                    {"physical", "mobile"},
                ),
                Concept(
                    "coin",
                    {"physical", "mobile"},
                ),
                Concept("color", scale=0.2),
                Concept("red", {"color"}, scale=0.3),
                Concept("blue", {"color"}),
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
    assert sibling.affinity == pytest.approx(2**-DETAIL)
    assert sibling.specificity == 1
    assert 0 < sibling.contribution < exact.contribution


def test_ancestor_only_fully_matches_when_requested(projections):
    (broad,) = Comparison.connection(projections, "entity", "cup")
    (narrow,) = Comparison.connection(projections, "cup", "entity")
    assert broad.affinity == 1
    assert broad.contribution == 1
    assert narrow.affinity == pytest.approx(2**-CUP)


def test_unspecified_color_and_different_color_are_distinct(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    (plain,) = Comparison.connection(projections, "cup", red)
    assert plain.affinity == 1
    assert plain.contribution == 1
    (missing,) = Comparison.connection(projections, red, "cup")
    assert missing.affinity == pytest.approx(2**-COLOR)
    assert missing.specificity == pytest.approx(CUP / (CUP + COLOR))
    unknown = match_terms(projections, red, "cup")
    conflict = match_terms(projections, red, blue)
    assert unknown.score == pytest.approx(2**-COLOR)
    assert conflict.score == pytest.approx(2**-COLOR)
    (different,) = Comparison.connection(projections, red, blue)
    assert different.affinity == missing.affinity
    assert different.specificity == 1
    assert different.contribution == pytest.approx(2**-COLOR)
    (color,) = Comparison.connection(projections, red, blue, (("color", 1),))
    assert color.affinity == pytest.approx(2**-COLOR)
    assert log_score(0, (color,), 0.5) == pytest.approx(0.5 * 2**-COLOR)


def test_direction_uses_only_requested_features(projections):
    broad = Composition({"physical"})
    detailed = Composition({"cup"})
    (forward,) = Comparison.connection(projections, broad, detailed)
    (reverse,) = Comparison.connection(projections, detailed, broad)
    assert forward.affinity == 1
    assert reverse.affinity == pytest.approx(2 ** -(CUP - 1))
    assert forward.contribution == 1
    assert reverse.specificity == pytest.approx(1 / CUP)


def test_slot_importance_and_confidence_scale_the_shared_axis_once(projections):
    (match,) = Comparison.connection(projections, "cup", "coin", (("entity", 0.25),))
    assert match.affinity == pytest.approx(2**-DETAIL)
    assert log_score(0, (match, match), 0.5) == pytest.approx(0.5 * 0.25 * 2**-DETAIL)


def test_selected_axis_matches_its_descendant_in_both_orders(projections):
    axis = (("mobile", 1),)
    (broad,) = Comparison.connection(projections, "mobile", "cup", axis)
    (narrow,) = Comparison.connection(projections, "cup", "mobile", axis)
    shared = INHERITED / CUP
    assert broad.affinity == 1
    assert narrow.affinity == pytest.approx(2**-DETAIL)
    assert broad.contribution == 1
    assert narrow.specificity == pytest.approx(shared)


def test_attribute_values_preserve_the_request_direction(projections):
    broad = Composition({"cup"}).modified("color", "color")
    red = Composition({"cup"}).modified("color", "red")
    assert match_terms(projections, broad, red, "color").score == 1
    assert match_terms(projections, red, broad, "color").score == pytest.approx(
        2**-COLOR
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


def test_only_request_levels_and_axes_set_the_deficit(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("room", {"physical"}),
        ]
    )
    terms = TurnProjections(space)
    (forward,) = Comparison.connection(terms, "cup", "room")
    (reverse,) = Comparison.connection(terms, "room", "cup")

    room = 1 - log2(0.2)
    assert forward.affinity == pytest.approx(2 ** -(CUP - 1))
    assert reverse.affinity == pytest.approx(2 ** -(room - 1))
    assert reverse.specificity == 1
    assert forward.specificity == pytest.approx(room / CUP)


def test_converging_paths_count_the_shared_link_once(projections):
    space = SemanticSpace(
        [
            Concept("domain", scale=0.5),
            Concept("entity", {"domain"}, scale=0.5),
            *(c for c in projections.space.concepts.values() if c.id != "entity"),
            Concept("other", {"entity"}),
            Concept(
                "item",
                {"physical", "mobile", "color"},
            ),
            Concept("peer", {"other", "color"}),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "item", "peer")
    # Both paths reach the same one-bit entity refinement.
    assert match.affinity == pytest.approx(2**-CUP)
    assert match.specificity == pytest.approx(COLOR / (1 + CUP))


@pytest.mark.parametrize("strength", [0.1, 0.4])
def test_weak_fine_match_preserves_stronger_ancestor(strength):
    space = SemanticSpace(
        [
            Concept("domain", scale=0.8),
            Concept("root", {"domain"}, scale=0.25),
            Concept("fine", {"root"}, scale=0.5),
            Concept("left", {"fine"}),
            Concept("right", SemanticVector({"fine": strength, "root": 1})),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    base = -log2(0.8)
    assert match.affinity == pytest.approx(
        2 ** -((base + 2 + 1) - max(base, strength * (base + 2)))
    )
    assert match.specificity == pytest.approx(strength)


def test_requested_attribute_can_match_at_an_intermediate_value(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("scarlet", {"red"}),
            Concept("crimson", {"red"}),
        ]
    )
    a, b = (Composition({"cup"}).modified("color", v) for v in ("scarlet", "crimson"))
    (match,) = Comparison.connection(TurnProjections(space), a, b, (("color", 1),))
    assert match.contribution == pytest.approx(0.3)


def test_adding_intermediate_ancestors_cannot_repeat_shared_evidence():
    def score(extra):
        space = SemanticSpace(
            [
                Concept("root", scale=0.5 if extra else 0.25),
                Concept("middle", {"root"}, scale=0.5),
                Concept("shared", {"middle"}, scale=0.4)
                if extra
                else Concept("shared", {"root"}, scale=0.4),
                Concept("left", {"shared"}),
                Concept("right", {"shared"}),
            ]
        )
        (match,) = Comparison.connection(TurnProjections(space), "left", "right")
        return match.contribution

    assert score(False) == score(True) == pytest.approx(0.4)


def test_selected_axis_excludes_other_refinements(projections):
    space = SemanticSpace(
        [
            *projections.space.concepts.values(),
            Concept("room", {"physical"}),
            Concept("hall", {"physical"}),
        ]
    )
    terms = TurnProjections(space)
    for request, scale in (("physical", 1), ("room", 0.2), ("hall", 0.2)):
        (match,) = Comparison.connection(terms, request, "cup")
        assert match.affinity == pytest.approx(scale)
        assert match.specificity == 1
        (selected,) = Comparison.connection(terms, request, "cup", (("physical", 1),))
        assert selected.affinity == match.affinity
        assert selected.specificity == pytest.approx(
            min(1, (1 - log2(0.2)) / (1 - log2(scale)))
        )


def test_zero_importance_has_no_contribution():
    terms = TurnProjections(SemanticSpace([Concept("root")]))
    (match,) = Comparison.connection(terms, "root", "root", (("root", 0),))
    assert match.affinity == 1
    assert match.contribution == 0


def test_each_requested_feature_keeps_its_own_reference():
    space = SemanticSpace(
        [
            Concept("domain", scale=0.6),
            Concept("a", {"domain"}, scale=0.4),
            Concept("b", {"domain"}, scale=0.3),
            Concept("first", {"a"}),
            Concept("second", {"b"}),
            Concept("candidate", {"a", "b"}),
        ]
    )
    request = Composition({"first", "second"})
    (match,) = Comparison.connection(TurnProjections(space), request, "candidate")
    assert match.affinity == pytest.approx(0.3)
    assert match.specificity == 1


def test_siblings_reach_the_same_resolution_but_share_only_the_ancestor():
    space = SemanticSpace(
        [
            Concept("domain", scale=0.6),
            Concept("root", {"domain"}, scale=0.2),
            Concept("left", {"root"}),
            Concept("right", {"root"}),
        ]
    )
    (match,) = Comparison.connection(TurnProjections(space), "left", "right")
    assert match.affinity == pytest.approx(0.2)
    assert match.specificity == 1


def test_redundant_dimension_preserves_orthogonality(projections):
    red = Composition({"cup"}).modified("color", "red")
    blue = Composition({"cup"}).modified("color", "blue")
    repeated = blue.modified("color", "color")
    for a, b in ((red, repeated), (repeated, red)):
        assert match_terms(projections, a, b, "color").score == pytest.approx(2**-COLOR)
        assert match_terms(projections, a, b) == match_terms(projections, red, blue)


def test_compiler_rejects_an_invalid_connection(projections):
    pair = Shape("pair", declared_slots=(Slot("adjacent", "point"),))
    other = Shape("other")
    child = Formation(
        Occurrence(1, projections.space.concepts["coin"], other), (), other
    )
    invalid = Formation(
        Occurrence(0, projections.space.concepts["cup"], pair), (child,), pair
    )
    assert invalid.complete and not invalid.is_valid()
    with pytest.raises(ValueError, match="Invalid formation connections"):
        interpret(invalid, projections.space)
