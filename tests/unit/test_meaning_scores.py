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


def test_shared_context_does_not_also_score_its_ancestors(space):
    cup = Meaning.from_term(space, "cup")
    room = Meaning.from_term(space, "room")
    # cup, container, context vs room, context. Only context overlaps.
    assert meaning_scores(space, cup, room) == pytest.approx((1 / 3, 1 / 3))
    assert meaning_scores(space, room, cup) == (0.5, 0.5)


def test_alignment_keeps_independent_labels(space):
    pair = Meaning.from_term(space, Composition({"cup", "blue"}))
    container = Meaning.from_term(space, "container")
    # container, blue, color vs container.
    assert meaning_scores(space, pair, container) == pytest.approx((1 / 3, 1 / 3))
    assert meaning_scores(space, container, pair) == (1, 1)


def test_unobserved_attribute_is_distinct_from_disagreement(space):
    cup = Composition({"cup"})
    red = Meaning.from_term(space, cup.modified("color", "red"))
    blue = Meaning.from_term(space, cup.modified("color", "blue"))
    negative = red.negate("attribute", "color")
    plain = Meaning.from_term(space, cup)
    assert meaning_scores(space, plain, red) == (1, 1)
    # The request retains cup, red and color. Only cup is supplied.
    assert meaning_scores(space, red, plain) == pytest.approx((1 / 3, 1 / 3))
    assert meaning_scores(space, red, negative) == pytest.approx((0, 1))
    assert meaning_scores(space, red, blue) == pytest.approx((2 / 3, 2 / 3))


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
