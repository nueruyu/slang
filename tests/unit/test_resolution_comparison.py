"""Directional comparison invariants on overlapping inheritance graphs."""

from itertools import combinations

import pytest
from slang_core.scoring import Comparison
from slang_core.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    SemanticVector,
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
    assert before.score == pytest.approx((0.5 + 0.5 + 1) / 3)
    assert after.score == pytest.approx((0.5 + 1 + 1) / 3)
    assert before.contribution == 0
    assert after.contribution == pytest.approx((1 - 0.2) / 3)


def test_every_candidate_extension_is_monotone():
    terms = graph()
    keys = set(terms.space.concepts)
    for n in range(1, len(keys)):
        for subset in combinations(sorted(keys), n):
            labels = set(subset)
            score = match_terms(terms, "q", Composition(labels)).contribution
            for extra in keys - labels:
                assert (
                    match_terms(terms, "q", Composition(labels | {extra})).contribution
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

    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("domain"),
                Concept("base", {"domain"}, scales={"domain": 0.7}),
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
    assert before.contribution == pytest.approx(0.3)
    assert after.contribution == before.contribution
    assert after.score == before.score


def test_unscaled_edge_keeps_agreement_without_inventing_resolution():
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
    assert match_terms(terms, "item", "root").score == 0.5
    assert match_terms(terms, "item", "branch").score == 0.5
    assert match_terms(terms, "item", "item").contribution == 0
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
    # The additional property affects coverage once.
    assert fit.agreement == 1
    assert match_terms(terms, "child", "child").specificity == 0.5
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
        assert match_terms(terms, "request", "request").specificity == pytest.approx(
            0.9
        )


def test_formed_and_named_terms_share_paths_and_keep_their_ids_local():
    red = Composition({"cup"}).modified("color", "red")
    space = SemanticSpace(
        [
            Concept("entity"),
            Concept("physical", {"entity"}, scales={"entity": 0.5}),
            Concept("mobile", {"entity"}, scales={"entity": 0.25}),
            Concept(
                "cup", {"physical", "mobile"}, scales={"physical": 0.2, "mobile": 0.1}
            ),
            Concept("color"),
            Concept("red", {"color"}, scales={"color": 0.1}),
            red.materialize("named"),
        ]
    )
    terms = TurnProjections(space)
    for left in (red, "named"):
        fit = match_terms(terms, left, "cup")
        assert fit.agreement == 1
        assert fit.coverage == pytest.approx(2 / 3)
        assert fit.contribution == pytest.approx((0.9 + 0.975) / 3)
        assert match_terms(terms, "cup", left) == match_terms(terms, "cup", "cup")
        assert match_terms(terms, left, left).contribution == pytest.approx(
            (0.99 + 0.9975 + 0.9) / 3
        )
    assert terms.concept(red).id != "named"
    assert terms.concept(red).id not in space.concepts
    assert match_terms(terms, red, "named").contribution == pytest.approx(
        (0.9 + 0.975 + 0.9) / 3
    )


def test_scoped_and_whole_resolution_start_at_the_requested_reference():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("domain"),
                Concept("axis", {"domain"}, scales={"domain": 0.5}),
                Concept("value", {"axis"}, scales={"axis": 0.2}),
                Concept("subject", attributes={"axis": {"value"}}),
            ]
        )
    )
    scoped = match_terms(terms, "subject", "subject", "axis")
    whole = match_terms(terms, "subject", "subject")
    assert scoped.score == whole.score == 1
    assert scoped.contribution == pytest.approx(0.8)
    assert whole.contribution == pytest.approx((0 + 0.9) / 2)


def test_contributions_are_multiplied_before_pooling_paths():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("domain"),
                Concept("a", {"domain"}, scales={"domain": 0.2}),
                Concept("b", {"domain"}, scales={"domain": 0.8}),
                Concept("peer", SemanticVector({"a": 0.25, "b": 1})),
            ]
        )
    )
    fit = match_terms(terms, Composition({"a", "b"}), "peer")
    assert fit.score == pytest.approx((0.25 + 1) / 2)
    assert fit.contribution == pytest.approx((0.25 * 0.8 + 1 * 0.2) / 2)
