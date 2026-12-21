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
                Concept("base"),
                Concept("a", {"base"}, scales={"base": 0.5}),
                Concept("b", {"base"}, scales={"base": 0.2}),
                Concept("c"),
                Concept(
                    "q",
                    {"a", "b", "c"} | ({"base"} if shortcut else set()),
                    scales={"a": 0.2, "b": 0.4, "c": 0.6},
                ),
                Concept("x", {"base", "c"}),
                Concept("y", {"base", "c", "b"}),
            ]
        )
    )


def test_extra_match_cannot_dilute_an_existing_match():
    terms = graph()
    before = match_terms(terms, "q", "x")
    after = match_terms(terms, "q", "y")
    assert after.score > before.score
    assert before.score == pytest.approx((0.2 * 0.5 / 2 + 0.4 * 0.2 / 2 + 0.6) / 3)
    assert after.score == pytest.approx((0.2 * 0.5 / 2 + 0.4 + 0.6) / 3)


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
                Concept("base"),
                Concept("a", {"base"}, scales={"base": 0.5}),
                Concept("b", {"base"}, scales={"base": 0.2}),
                Concept("request", {"a"}, scales={"a": 0.2}),
                Concept("before", {"b"}),
                Concept("after", SemanticVector({"b": 1, "a": 0.01})),
            ]
        )
    )
    before = match_terms(terms, "request", "before")
    after = match_terms(terms, "request", "after")
    assert before.score == pytest.approx(0.2 * 0.5)
    assert after.score == before.score


def test_unscaled_edge_keeps_denominator_and_evidence_below_gap():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("branch", {"root"}),
                Concept("other"),
                Concept("item", {"branch", "other"}, scales={"branch": 0.4}),
            ]
        )
    )
    assert match_terms(terms, "item", "root").score == 0
    assert match_terms(terms, "item", "branch").score == 0.4 / 2
    assert match_terms(terms, "branch", "item").score == 1
    assert match_terms(terms, "item", "item").score == 1


def test_derived_constraint_scales_reach_the_comparison():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("parent"),
                Concept("property", partition={"a", "b"}),
                Concept("a", {"property"}),
                Concept("b", {"property"}),
                Concept("child", {"parent"}, attributes={"property": {"a"}}),
            ]
        )
    )
    fit = match_terms(terms, "child", "parent")
    # The parent supplies one of two requested features at half resolution.
    assert fit.agreement == 0.5
    assert fit.coverage == 0.5
    assert match_terms(terms, "parent", "child").score == 1


def test_equivalent_subdivision_preserves_the_path_product():
    for links in ({"root": 0.1}, {"middle": 0.2}):
        terms = TurnProjections(
            SemanticSpace(
                [
                    Concept("root"),
                    Concept("middle", {"root"}, scales={"root": 0.5}),
                    Concept("request", set(links), scales=links),
                ]
            )
        )
        assert match_terms(terms, "request", "root").score == 0.1
