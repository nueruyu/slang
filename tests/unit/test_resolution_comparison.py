"""Directional comparison invariants on overlapping inheritance graphs."""

from itertools import combinations
from math import log2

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
    total = max(-log2(0.5 * 0.2), -log2(0.2 * 0.4), -log2(0.6))
    assert before.score == before.contribution == 0
    assert after.score == after.specificity == pytest.approx(-log2(0.2) / total)


def test_adding_requested_features_is_monotone():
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
    base = -log2(0.7)
    requested = base + 1 - log2(0.2)
    assert before.score == pytest.approx(base / requested)
    assert before.specificity == pytest.approx((base - log2(0.2)) / requested)
    # The weak a route cannot borrow the full ancestor strength from b.
    assert 0.01 * (base + 1) < base
    assert after == before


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
    assert match_terms(terms, "item", "root").score == 0
    assert match_terms(terms, "item", "branch").score == 0
    assert match_terms(terms, "item", "item").contribution == 1
    assert match_terms(terms, "branch", "item").contribution == 0
    assert match_terms(terms, "branch", "item").score == 1
    assert match_terms(terms, "item", "item").score == 1


def test_derived_constraint_scales_reach_the_comparison():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("domain"),
                Concept("parent", {"domain"}, scales={"domain": 0.5}),
                Concept("property", partition={"a", "b"}),
                Concept("a", {"property"}),
                Concept("b", {"property"}),
                Concept("child", {"parent"}, attributes={"property": {"a"}}),
            ]
        )
    )
    fit = match_terms(terms, "child", "parent")
    # The additional property affects the score once.
    assert match_terms(terms, "child", "child").specificity == 1
    assert fit.score == 0.5
    assert match_terms(terms, "parent", "child").score == 1


def test_equivalent_subdivision_preserves_the_path_product():
    for links in ({"root": 0.1}, {"middle": 0.2}):
        terms = TurnProjections(
            SemanticSpace(
                [
                    Concept("domain"),
                    Concept("root", {"domain"}, scales={"domain": 0.5}),
                    Concept("middle", {"root"}, scales={"root": 0.5}),
                    Concept("request", set(links), scales=links),
                ]
            )
        )
        assert match_terms(terms, "request", "root").contribution == pytest.approx(
            (1 / (1 - log2(0.1))) ** 2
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
        cup = max(-log2(0.5 * 0.2), -log2(0.25 * 0.1))
        assert fit.score == pytest.approx(cup / (cup - log2(0.1)))
        assert fit.specificity == fit.score
        forward = match_terms(terms, "cup", left)
        assert forward.score == 1
        assert forward.contribution == 1
        assert match_terms(terms, left, left).contribution == 1
    assert terms.concept(red).id != "named"
    assert terms.concept(red).id not in space.concepts
    assert match_terms(terms, red, "named").contribution == 1


def test_scoped_and_whole_resolution_start_at_the_requested_reference():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("domain"),
                Concept("axis", {"domain"}, scales={"domain": 0.5}),
                Concept("value", {"axis"}, scales={"axis": 0.2}),
                Concept(
                    "subject",
                    {"domain"},
                    scales={"domain": 0.0625},
                    attributes={"axis": {"value"}},
                ),
            ]
        )
    )
    scoped = match_terms(terms, "subject", "subject", "axis")
    whole = match_terms(terms, "subject", "subject")
    assert scoped.score == whole.score == 1
    assert scoped.contribution == whole.contribution == 1
    other = Composition({"domain"}).modified("axis", "value")
    assert match_terms(terms, "subject", other, "axis").contribution == 1
    value = -log2(0.2)
    residual = 4 - value
    assert match_terms(terms, "subject", other).contribution == pytest.approx(
        value / (value + residual) * (1 + value) / (1 + value + residual)
    )


def test_activation_weights_each_refinement_before_pooling():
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
    a, b = -log2(0.2), -log2(0.8)
    assert fit.score == fit.specificity == pytest.approx(max(0.25 * a, b) / max(a, b))


def test_longest_information_path_keeps_shorter_ancestors_searchable():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("short", {"root"}, scales={"root": 0.5}),
                Concept("long", {"root"}, scales={"root": 0.125}),
                Concept("item", {"short", "long"}, scales={"short": 0.25, "long": 0.5}),
                Concept("color"),
                Concept("red", {"color"}, scales={"color": 0.5}),
                Concept("blue", {"color"}, scales={"color": 0.5}),
            ]
        )
    )
    red = Composition({"item"}).modified("color", "red")
    blue = Composition({"item"}).modified("color", "blue")
    # Three bits via short, four via long, plus one independent color bit.
    assert match_terms(terms, red, blue).score == pytest.approx(4 / 5)
    assert match_terms(terms, "short", "item").score == 1
    assert match_terms(terms, "short", "item").contribution == 1
    assert match_terms(terms, "short", "item", "short").contribution == 1
    assert match_terms(terms, red, blue, "color").score == 0


def test_equal_paths_do_not_count_twice_or_hide_either_parent():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("a", {"root"}, scales={"root": 0.25}),
                Concept("b", {"root"}, scales={"root": 0.5}),
                Concept("child", {"a", "b"}, scales={"a": 0.5, "b": 0.25}),
            ]
        )
    )
    for parent, shared in [("a", 2), ("b", 1)]:
        assert match_terms(terms, "child", parent).score == pytest.approx(shared / 3)
        assert match_terms(terms, parent, "child").score == 1
        assert match_terms(terms, parent, "child", "root").score == 1
