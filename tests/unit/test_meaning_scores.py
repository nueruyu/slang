"""Compare semantic evidence without parsing, memory or candidate normalization."""

import pytest
from slang_core.scoring import meaning_scores
from slang_core.semantic import Composition, Concept, Meaning, SemanticSpace


@pytest.fixture
def space():
    parents = {
        "root": set(),
        "context": {"root"},
        "container": {"root"},
        "cup": {"container", "context"},
        "room": {"context"},
        "color": set(),
        "red": {"color"},
        "blue": {"color"},
    }
    return SemanticSpace([Concept(k, p, specificity=1) for k, p in parents.items()])


def test_explicit_ancestor_sets_resolution_even_with_multiple_parents(space):
    cup = Meaning.from_term(space, "cup")
    for parent in ("container", "root"):
        ancestor = Meaning.from_term(space, parent)
        assert meaning_scores(space, cup, ancestor) == (1, 1)
        assert meaning_scores(space, ancestor, cup) == (1, 1)


def test_shared_context_and_inherited_root_each_contribute_once(space):
    cup = Meaning.from_term(space, "cup")
    room = Meaning.from_term(space, "room")
    # cup, container, context, root vs room, context, root.
    assert meaning_scores(space, cup, room) == (0.5, 0.5)
    assert meaning_scores(space, room, cup) == pytest.approx((2 / 3, 2 / 3))


def test_alignment_keeps_independent_labels(space):
    pair = Meaning.from_term(space, Composition({"cup", "blue"}))
    container = Meaning.from_term(space, "container")
    # container, root, blue, color vs container, root.
    assert meaning_scores(space, pair, container) == (0.5, 0.5)
    assert meaning_scores(space, container, pair) == (1, 1)


def test_unobserved_attribute_is_distinct_from_disagreement(space):
    cup = Composition({"cup"})
    red = Meaning.from_term(space, cup.modified("color", "red"))
    blue = Meaning.from_term(space, cup.modified("color", "blue"))
    negative = red.negate("attribute", "color")
    plain = Meaning.from_term(space, cup)
    assert meaning_scores(space, plain, red) == (1, 1)
    # Missing color aligns to the plain description. Explicit color stays.
    assert meaning_scores(space, red, plain) == (1, 1)
    assert meaning_scores(space, red, negative) == pytest.approx((3 / 5, 1))
    assert meaning_scores(space, red, blue) == pytest.approx((5 / 6, 5 / 6))


def test_equal_coordinates_in_different_roles_do_not_match(space):
    value = Meaning.from_term(space, "cup")
    assert meaning_scores(space, value.under("target"), value.under("value")) == (0, 0)
    assert meaning_scores(space, value, Meaning(())) == (0, 0)


def test_multiple_routes_to_an_explicit_parent_do_not_reduce_agreement():
    space = SemanticSpace(
        [
            Concept("leaf", {"middle", "root"}),
            Concept("middle", {"root"}),
            Concept("root"),
        ]
    )
    leaf = Meaning.from_term(space, "leaf")
    assert meaning_scores(space, leaf, Meaning.from_term(space, "root")) == (1, 1)


def test_candidate_strength_cannot_expand_the_request(space):
    from slang_core.semantic import SemanticVector

    weak = Meaning.project(space, {(): SemanticVector({"root": 0.25})})
    strong = Meaning.from_term(space, "root")
    assert meaning_scores(space, weak, strong) == (1, 1)
    assert meaning_scores(space, strong, weak) == (0.25, 0.25)
    assert meaning_scores(space, strong, weak.negate()) == (-0.25, 0.25)
    assert meaning_scores(space, Meaning(()), strong) == (0, 0)


def test_matching_labels_keep_direct_and_inherited_features_in_both_directions(space):
    from slang_core.scoring._meaning import _aligned

    plain = Meaning.from_term(space, "cup")
    red = Meaning.from_term(space, Composition({"cup"}).modified("color", "red"))
    expected = {((), axis): (1.0,) for axis in ("cup", "container", "context", "root")}
    for left, right in ((plain, plain), (plain, red), (red, plain)):
        assert _aligned(space, left, right) == expected
        assert meaning_scores(space, left, right) == (1, 1)


def test_different_labels_still_differ_when_features_coincide():
    space = SemanticSpace(
        [
            Concept("one", {"mobile", "solid"}),
            Concept("two", {"mobile", "solid"}),
            Concept("mobile", {"spatial"}),
            Concept("solid"),
            Concept("spatial"),
        ]
    )
    one, two = (Meaning.from_term(space, label) for label in ("one", "two"))
    shared = sum(space.weights[k] for k in ("mobile", "solid", "spatial"))
    expected = shared / (shared + space.weights["one"])
    assert meaning_scores(space, one, two) == pytest.approx((expected, expected))


def test_inherited_features_still_score_when_the_shared_label_has_zero_weight():
    space = SemanticSpace(
        [
            Concept("item", {"mobile"}, specificity=0),
            Concept("mobile", {"spatial"}, specificity=0),
            Concept("spatial", specificity=1),
            Concept("color"),
            Concept("red", {"color"}),
        ]
    )
    plain = Meaning.from_term(space, "item")
    red = Meaning.from_term(space, Composition({"item"}).modified("color", "red"))
    assert meaning_scores(space, red, plain) == (1, 1)
    assert meaning_scores(space, plain, red) == (1, 1)
