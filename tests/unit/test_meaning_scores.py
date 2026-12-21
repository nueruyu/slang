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


def compare(space, a, b):
    scores = meaning_scores(space, a, b)
    assert scores == pytest.approx(meaning_scores(space, b, a))
    return scores


def test_explicit_ancestor_sets_resolution_even_with_multiple_parents(space):
    cup = Meaning.from_term(space, "cup")
    for parent in ("container", "root"):
        assert compare(space, cup, Meaning.from_term(space, parent)) == (1, 1)


def test_shared_context_does_not_also_score_its_ancestors(space):
    cup = Meaning.from_term(space, "cup")
    room = Meaning.from_term(space, "room")
    # cup, container, context vs room, context. Only context overlaps.
    assert compare(space, cup, room) == pytest.approx((2 / 5, 2 / 5))


def test_alignment_keeps_independent_labels(space):
    pair = Meaning.from_term(space, Composition({"cup", "blue"}))
    container = Meaning.from_term(space, "container")
    # container, blue, color vs container.
    assert compare(space, pair, container) == pytest.approx((1 / 2, 1 / 2))


def test_unobserved_attribute_is_distinct_from_disagreement(space):
    cup = Composition({"cup"})
    red = Meaning.from_term(space, cup.modified("color", "red"))
    blue = Meaning.from_term(space, cup.modified("color", "blue"))
    negative = red.negate("attribute", "color")
    assert compare(space, red, Meaning.from_term(space, cup)) == (1, 1)
    assert compare(space, red, negative) == pytest.approx((0, 1))
    assert compare(space, red, blue) == pytest.approx((2 / 3, 2 / 3))


def test_equal_coordinates_in_different_roles_do_not_match(space):
    value = Meaning.from_term(space, "cup")
    assert compare(space, value.under("target"), value.under("value")) == (0, 0)
    assert compare(space, value, Meaning(())) == (0, 0)


def test_multiple_routes_to_an_explicit_parent_do_not_reduce_agreement():
    space = SemanticSpace(
        [
            Concept("leaf", {"middle", "root"}),
            Concept("middle", {"root"}),
            Concept("root"),
        ]
    )
    leaf = Meaning.from_term(space, "leaf")
    assert compare(space, leaf, Meaning.from_term(space, "root")) == (1, 1)
