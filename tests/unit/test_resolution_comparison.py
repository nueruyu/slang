"""Directional comparison invariants on overlapping inheritance graphs."""

from itertools import combinations

import pytest
from slang_core.scoring import Comparison
from slang_core.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    TurnProjections,
    match_terms,
)


def graph(*, shortcut=False):
    return TurnProjections(
        SemanticSpace(
            [
                Concept("base", specificity=0.1),
                Concept("a", {"base"}, specificity=0.3),
                Concept("b", {"base"}, specificity=0.2),
                Concept("c", specificity=0.7),
                Concept(
                    "q",
                    {"a", "b", "c"} | ({"base"} if shortcut else set()),
                    specificity=0.9,
                ),
                Concept("x", {"base", "c"}, specificity=0.9),
                Concept("y", {"base", "c", "b"}, specificity=0.9),
            ]
        )
    )


def test_extra_match_cannot_dilute_an_existing_match():
    terms = graph()
    before = match_terms(terms, "q", "x")
    after = match_terms(terms, "q", "y")
    assert after.score > before.score
    assert before.score == pytest.approx((0.1**2 + 0.7**2) / (3 * 0.9**2))
    assert after.score == pytest.approx((0.1**2 / 2 + 0.2**2 + 0.7**2) / (3 * 0.9**2))


def test_every_candidate_extension_is_monotone():
    terms = graph()
    keys = set(terms.space.concepts)
    for n in range(1, len(keys)):
        for subset in combinations(sorted(keys), n):
            labels = set(subset)
            score = match_terms(terms, "q", Composition(labels)).score
            for extra in keys - labels:
                assert (
                    match_terms(terms, "q", Composition(labels | {extra})).score
                    >= score
                )


def test_redundant_labels_and_shortcut_edges_cannot_change_either_direction():
    terms = graph()
    for left, right in (("q", "x"), ("x", "q")):
        expected = match_terms(terms, left, right)
        assert match_terms(terms, left, Composition({right, "base"})) == expected
        assert match_terms(terms, Composition({left, "base"}), right) == expected
        assert match_terms(graph(shortcut=True), left, right) == expected


def test_context_and_slot_compare_the_same_inherited_features():
    terms = graph()
    context = Comparison.compare(terms, "q", "y", "base")
    (slot,) = Comparison.connection(terms, "q", "y", (("base", 1),))
    assert context == slot
    assert context.affinity == match_terms(terms, "q", "y", "base").score


def test_weak_new_coordinate_does_not_dilute_a_shared_ancestor():
    from slang_core.semantic import SemanticVector

    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("base", specificity=0.3),
                Concept("a", {"base"}, specificity=0.5),
                Concept("b", {"base"}, specificity=0.5),
                Concept("request", {"a"}, specificity=0.9),
                Concept("before", {"b"}, specificity=0.9),
                Concept("after", SemanticVector({"b": 1, "a": 0.01}), specificity=0.9),
            ]
        )
    )
    before = match_terms(terms, "request", "before")
    after = match_terms(terms, "request", "after")
    assert before.score == pytest.approx((0.3 / 0.9) ** 2)
    assert after.score == before.score
