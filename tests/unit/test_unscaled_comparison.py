"""Unknown calibration borrows only within the requested comparison scope."""

import pytest
from slang_core.models.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    match_terms,
)


@pytest.fixture
def terms():
    return TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.125),
                Concept("object", {"root"}),
                Concept("axis", partition={"known", "other"}),
                Concept("known", {"axis"}),
                Concept("other", {"axis"}),
                Concept("unknown", {"axis"}),
                Concept("unrelated"),
            ]
        )
    )


def value(name, activation=1):
    return Composition({"object"}, attributes={"axis": {name: activation}})


@pytest.mark.parametrize("left,right", [("known", "unknown"), ("unknown", "known")])
def test_one_unknown_value_uses_the_other_values_information(terms, left, right):
    # The two declared alternatives supply one bit; the undeclared child borrows it.
    fit = match_terms(terms, value(left), value(right), "axis")
    assert fit.score == 0.5
    assert fit.specificity == 1
    assert fit.contribution == 0.5
    assert terms.space.relative_scale("unknown", "axis") is None


@pytest.mark.parametrize(
    "a,b,score", [(1, 1, 1), (-1, -1, 1), (1, -1, 0.25), (0.5, -1, 0.5), (2, 1, 0.5)]
)
def test_unknown_scale_preserves_signed_numeric_values(terms, a, b, score):
    fit = match_terms(terms, value("unknown", a), value("unknown", b), "axis")
    assert fit.score == pytest.approx(score)
    assert fit.specificity == 1


def test_absence_is_not_an_unknown_scale_and_unset_is_not_a_value(terms):
    request = value("unknown")
    exact = match_terms(terms, request, request, "axis")
    missing = match_terms(terms, request, "object", "axis")
    unset = match_terms(
        terms, request, Composition({"object"}, attributes={"axis": {}}), "axis"
    )
    assert exact.score == 1
    assert missing.score == 0.5
    assert unset.score == 1
    # Unknown calibration does not fabricate a supplied value or ownership.
    assert unset.specificity == 0


def test_root_without_parent_is_reusable_without_mutating_definition(terms):
    assert match_terms(terms, "unrelated", "unrelated").contribution == 1
    assert match_terms(terms, "unrelated", "object").score < 1
    assert not terms.space.concepts["unrelated"].labels


def test_known_unit_scale_is_not_replaced_by_unit_information():
    projections = TurnProjections(
        SemanticSpace(
            [
                Concept("axis", partition={"zero"}),
                Concept("zero", {"axis"}),
                Concept("unknown", {"axis"}),
            ]
        )
    )
    for a, b in [("zero", "unknown"), ("unknown", "zero")]:
        fit = match_terms(projections, a, b)
        assert fit.score == 1  # -log2(1) = 0, not the unknown/unknown unit weight.
        assert fit.specificity == 1
    assert match_terms(projections, "zero", "zero").specificity == 0


def test_irrelevant_candidate_scope_does_not_calibrate_the_requested_scope(terms):
    request = value("unknown")
    extra = Composition(
        {"object"}, attributes={"axis": {"unknown": 1}, "unrelated": {"known": 1}}
    )
    assert match_terms(terms, request, extra) == match_terms(terms, request, request)


def test_formed_and_explicit_vectors_share_the_same_scale_resolution(terms):
    request = value("unknown")
    explicit = SemanticVector(
        {"object": 1, "root": 1, ("axis", "unknown"): 1, ("axis", "axis"): 1}
    )
    assert match_terms(terms, request, explicit) == match_terms(terms, request, request)


def test_two_bits_are_borrowed_in_either_direction_without_changing_activation():
    names = {"known", "b", "c", "d"}
    p = TurnProjections(
        SemanticSpace(
            [
                Concept("axis", partition=names),
                *(Concept(n, {"axis"}) for n in names | {"unknown"}),
            ]
        )
    )
    for a, b in [("known", "unknown"), ("unknown", "known")]:
        request = Composition(frozenset(), attributes={"axis": {a: 0.5}})
        candidate = Composition(frozenset(), attributes={"axis": {b: 1}})
        fit = match_terms(p, request, candidate, "axis")
        assert fit.score == 0.5  # half activation * two bits, zero overlap
        assert fit.specificity == 1


def test_unknown_field_borrows_the_whole_calibrated_path_not_just_one_edge():
    p = TurnProjections(
        SemanticSpace(
            [
                Concept("axis", partition={"branch", "other"}),
                Concept("branch", {"axis"}, scale=0.125),
                Concept("other", {"axis"}),
                Concept("known", {"branch"}),
                Concept("unknown", {"axis"}),
            ]
        )
    )
    request = Composition(frozenset(), attributes={"axis": {"unknown": 1}})
    target = Composition(frozenset(), attributes={"axis": {"known": 1}})
    assert match_terms(p, request, target).score == 2**-4
    assert match_terms(p, target, request).score == 2**-4


def test_empty_description_does_not_borrow_a_present_subjects_scale(terms):
    fit = match_terms(terms, "object", Composition(frozenset()))
    assert fit.score == 0.125
    assert fit.specificity == 0


def test_borrowed_scale_preserves_a_fractional_shared_prefix():
    names = {"known", *(f"alternative_{i}" for i in range(7))}
    p = TurnProjections(
        SemanticSpace(
            [
                Concept("axis", scale=0.5),
                Concept("branch", {"axis"}, partition=names),
                *(Concept(n, {"branch"}) for n in names | {"unknown"}),
            ]
        )
    )
    request = Composition(frozenset(), attributes={"axis": {"known": 1}})
    target = Composition(frozenset(), attributes={"axis": {"unknown": 0.25}})
    fit = match_terms(p, request, target)
    assert fit.score == pytest.approx(2 ** -(4 - 0.25))
    assert fit.specificity == 1
