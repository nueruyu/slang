"""Agreement depends on unmatched information, not shared information volume."""

import pytest
from slang_core.models.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    TurnProjections,
    match_terms,
)


@pytest.mark.parametrize("common_scale", [0.5, 0.125, 2**-20])
def test_shared_information_cannot_dilute_an_unmatched_refinement(common_scale):
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=common_scale),
                Concept("base", {"root"}, scale=0.25),
                Concept("request", {"base"}),
                Concept("candidate", {"base"}),
            ]
        )
    )
    # The unmatched refinement always adds two bits beyond the shared base.
    assert match_terms(terms, "request", "candidate").score == pytest.approx(0.25)
    assert match_terms(terms, "base", "request").score == 1


def test_independent_deficits_multiply_without_a_second_comparison():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("object"),
                Concept("first", scale=0.25),
                Concept("second", scale=0.125),
                Concept("a", {"first"}),
                Concept("b", {"first"}),
                Concept("c", {"second"}),
                Concept("d", {"second"}),
            ]
        )
    )

    def concept(first, second):
        return Composition({"object"}, {"first": {first: 1}, "second": {second: 1}})

    query = concept("a", "c")
    assert match_terms(terms, query, concept("b", "c")).score == 0.25
    assert match_terms(terms, query, concept("a", "d")).score == 0.125
    assert match_terms(terms, query, concept("b", "d")).score == 0.25 * 0.125


@pytest.mark.parametrize(
    "coefficient, affinity, specificity",
    [
        (1, 1, 1),
        (2, 1, 1),
        (0.5, 0.5, 0.5),
        (-1, 1 / 16, 1),
        (-2, 1 / 16, 1),
    ],
)
def test_signed_magnitude_changes_deficit_and_resolution_separately(
    coefficient, affinity, specificity
):
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("object"),
                Concept("field", scale=0.25),
                Concept("value", {"field"}),
            ]
        )
    )
    query = Composition({"object"}, {"field": {"value": 1}})
    candidate = Composition({"object"}, {"field": {"value": coefficient}})
    fit = match_terms(terms, query, candidate)
    assert fit.score == affinity
    assert fit.specificity == specificity
