"""Comparison results must not depend on evaluation order or storage."""

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference._concept_lookup import ConceptLookup, remembered_fit
from slang_core.models.common import NEGATED
from slang_core.models.memory import Memory
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import (
    Composition,
    Concept,
    TurnProjections,
    match_terms,
)


@pytest.fixture
def heap():
    vocabulary = [
        Concept("root", scale=1 / 16),
        Concept("thing", {"root"}, scale=1 / 4),
        Concept("color", scale=1 / 4),
        Concept("red", {"color"}),
        Concept("blue", {"color"}),
        Concept("link"),
        Concept("rel", {"root"}),
        Concept("left", {"thing"}),
        Concept("right", {"thing"}, attributes={"color": {"red"}}),
        Concept("mid", {"rel"}, attributes={"link": {"right"}}),
        Concept("fine", {"thing"}),
    ]
    return ConceptHeap({c.id: c for c in vocabulary})


def linked(value):
    return Composition({"rel"}).modified("link", value)


def test_nested_request_isolated_in_both_orders(heap):
    heap.commit({("rel", "link"): "mid"})
    request = linked(linked("left"))
    query = Interpretation.of(BoundOperation("read", request, "link"))
    reference, indexed = Memory(heap), new_memory(heap)
    for state in (reference, indexed):
        state.publish([{("left", "color"): color} for color in ("red", "blue")])
    expected = execute(reference, (query,))
    assert execute(indexed, (query,)).candidates == expected.candidates
    worlds = list(indexed.worlds())
    from slang_core.implementations.storage.cache._references import (
        CachedConceptComparison,
    )

    for order in (worlds, worlds[::-1]):
        choices = ConceptLookup(indexed, comparison=CachedConceptComparison)
        scores = {}
        for local, _ in order:
            color = local["left", "color"]
            scores[color] = dict(choices.contributions(request, local))["rel"]
            direct = remembered_fit(
                TurnProjections(heap.space), heap, request, "rel", local
            )
            assert scores[color] == direct.contribution
        assert scores["red"] > scores["blue"]


def test_bound_value_uses_same_axis_for_all_storage_forms(heap):
    projections = TurnProjections(heap.space)
    request = Composition({"thing"}).modified("color", "red")
    formed = Composition({"thing"}).modified("color", Composition({"red"}))
    with heap.temporary():
        red = heap.create(Composition({"red"}))
        stored = remembered_fit(
            projections, heap, request, "thing", {("thing", "color"): red}
        )
        expected = match_terms(projections, request, request)
        assert stored == expected
        assert match_terms(projections, formed, request) == expected
        assert match_terms(projections, request, formed) == expected


def test_finer_endpoint_satisfies_the_requested_resolution(heap):
    fit = match_terms(TurnProjections(heap.space), linked("thing"), linked("fine"))
    assert fit.score == 1
    assert fit.specificity == 1


def test_unrequested_attribute_independent_of_caller(heap):
    heap.commit({("thing", "color"): "red"})
    state = new_memory(heap)
    choices = ConceptLookup(state)
    reference = dict(choices.contributions("thing", {}))["thing"]
    normal = remembered_fit(TurnProjections(heap.space), heap, "thing", "thing", {})
    assert normal.contribution == reference == 1


def test_negative_coordinate_does_not_reverse_another_value(heap):
    p = TurnProjections(heap.space)
    thing = Composition({"thing"})
    red = thing.modified("color", "red")
    not_red = thing.modified("color", "red", NEGATED)
    not_blue = thing.modified("color", "blue", NEGATED)
    assert match_terms(p, red, not_red, "color").score == 1 / 16
    assert match_terms(p, red, not_blue, "color").score == 0.25
    assert match_terms(p, not_blue, red, "color").score == 0.25
    assert match_terms(p, red, not_blue).score == match_terms(p, red, thing).score


def test_unrequested_value_cannot_dilute_a_satisfied_field(heap):
    p = TurnProjections(heap.space)
    red = Composition({"thing"}).modified("color", "red")
    both = red.modified("color", "blue")
    fit = match_terms(p, red, both)
    assert fit.score == 1
    assert fit.specificity == 1


def test_calculated_coordinates_survive_resolution(heap):
    from slang_core.models.semantic import evaluate

    p = TurnProjections(heap.space)
    with heap.temporary():
        result = heap.allocate(
            next(
                evaluate(
                    ("add", "left", "right"),
                    left=heap.meaning("red"),
                    right=heap.meaning("blue"),
                )
            )
        )
        stored = remembered_fit(p, heap, "thing", "thing", {("thing", "color"): result})
        assert stored.contribution == 1
        red = Composition({"thing"}).modified("color", "red")
        both = red.modified("color", "blue")
        assert remembered_fit(
            p, heap, red, "thing", {("thing", "color"): result}
        ) == match_terms(p, red, both)
        assert remembered_fit(p, heap, "red", result, {}).score > 0


def test_uncalibrated_child_still_affects_agreement():
    from slang_core.models.semantic import SemanticSpace

    p = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.25),
                Concept("rel", {"root"}),
                Concept("link"),
                Concept("x"),
                Concept("y"),
            ]
        )
    )
    assert match_terms(p, linked("x"), linked("x")).score == 1
    assert match_terms(p, linked("x"), "rel").score < 1
    assert match_terms(p, linked("x"), linked("y")).score < 1


def test_inherited_attribute_scores_above_a_missing_attribute():
    concepts = [
        Concept("root", scale=0.25),
        Concept("item", {"root"}),
        Concept("feature", attributes={"axis": {"value"}}),
        Concept("axis", scale=0.25),
        Concept("value", {"axis"}),
    ]
    state = new_memory(ConceptHeap({c.id: c for c in concepts}))
    terms = TurnProjections(state.heap.space)
    partial = Composition({"item"})
    complete = Composition({"item", "feature"})
    exact = match_terms(terms, complete, complete)
    incomplete = match_terms(terms, complete, partial)
    assert exact.score == pytest.approx(1)
    assert exact.contribution == pytest.approx(1)
    assert 0 < incomplete.contribution < exact.contribution
