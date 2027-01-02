from math import log2

import pytest
from slang_core.models.common import NEGATED, UNION
from slang_core.models.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    match_terms,
)
from slang_language import load_knowledge


@pytest.fixture
def terms():
    return TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.005),
                Concept("object", {"root"}, scale=0.1),
                Concept("axis", scale=0.1),
                Concept("a", {"axis"}),
                Concept("b", {"axis"}),
                Concept("named", {"object"}, attributes={"axis": {"a"}}),
            ]
        )
    )


A = Composition({"object"}).modified("axis", "a")
B = Composition({"object"}).modified("axis", "b")
BASE = -log2(0.005)
VALUE = -log2(0.1)


class FixedMeaning:
    def __init__(self, meaning):
        self.meaning = meaning

    def resolve(self, concept):
        return self.meaning, None


@pytest.mark.parametrize("term", [A, "named"])
def test_missing_and_conflicting_values(terms, term):
    forward = match_terms(terms, "object", term)
    reverse = match_terms(terms, term, "object")
    conflict = match_terms(terms, term, B)
    assert forward.score == 1
    assert forward.contribution == 1
    assert reverse.specificity == pytest.approx(BASE / (BASE + VALUE))
    assert reverse.score == pytest.approx(0.1)
    assert conflict.contribution == pytest.approx(0.1)
    assert match_terms(terms, term, A).contribution == 1
    assert match_terms(terms, term, B, "axis").contribution == pytest.approx(0.1)
    assert match_terms(terms, term, B, "root").contribution == 1


def test_residual(terms):
    from dataclasses import replace

    terms = TurnProjections(
        SemanticSpace(
            [
                replace(c, scale=0.05) if c.id == "object" else c
                for c in terms.space.concepts.values()
            ]
        )
    )
    assert match_terms(terms, "named", A).contribution == pytest.approx(
        0.5 * (BASE + VALUE) / (BASE + VALUE + 1)
    )


@pytest.mark.parametrize(
    "dataset", ["datasets/spatial-world", "examples/minimal-world/knowledge.json"]
)
def test_self_agreement(dataset):
    space = load_knowledge(dataset).space
    projections = TurnProjections(space)
    for key in space.concepts:
        assert match_terms(projections, key, key).score == 1


def test_redundant_inheritance_and_unrelated_growth():
    for labels in [{"mid"}, {"mid", "root"}]:
        space = SemanticSpace(
            [
                Concept("root", scale=0.25),
                Concept("mid", {"root"}, scale=0.5),
                Concept("child", labels),
                Concept("extra"),
            ]
        )
        assert match_terms(TurnProjections(space), "mid", "child").contribution == 1


def test_selected_axis_retains_its_own_information_without_other_branches():
    projections = TurnProjections(load_knowledge("datasets/spatial-world").space)
    location = -log2(0.5 * 0.05)
    fit = match_terms(projections, "at", "cup", "spatial")
    assert fit.score == pytest.approx(2**-location)
    assert fit.specificity == 1
    for axis in ("cup", "spatial"):
        assert match_terms(projections, axis, axis, axis).contribution == 1
    red = Composition({"cup"}).modified("color_value", "red")
    assert match_terms(projections, "cup", red, "cup").contribution == 1


def test_inherited_strength_follows_each_link_and_keeps_the_strongest_path():
    space = SemanticSpace(
        [
            Concept("root", scale=0.5),
            Concept("weak", SemanticVector({"root": 0.1})),
            Concept("other", SemanticVector({"root": 0.5})),
            Concept("child", SemanticVector({"weak": 0.8, "other": 0.25})),
            Concept("leaf", {"weak"}),
        ]
    )
    concepts = space.concepts
    assert concepts["leaf"].meaning(concepts).coordinates["root"] == 0.1
    assert concepts["child"].meaning(concepts).coordinates["root"] == 0.125
    terms = TurnProjections(space)
    assert match_terms(terms, "leaf", "weak").contribution == 1
    assert match_terms(terms, "child", "weak").score == pytest.approx(
        2 ** -(0.25 * 0.5 - 0.8 * 0.1)
    )
    assert match_terms(terms, "weak", "child").score == pytest.approx(
        2 ** -(0.1 - 0.08)
    )


def test_unscaled_value_is_observed_even_beside_calibrated_information():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.5),
                Concept("object", {"root"}),
                Concept("axis"),
                Concept("a", {"axis"}),
                Concept("b", {"axis"}),
            ]
        )
    )
    exact = match_terms(terms, A, A)
    missing = match_terms(terms, A, "object")
    conflict = match_terms(terms, A, B)
    assert exact.score == exact.contribution == 1
    assert 0 < missing.score < 1
    assert conflict.score == missing.score == 0.5
    assert conflict.contribution < exact.contribution
    assert match_terms(terms, A, B, "axis").score == 0.5
    assert match_terms(terms, A, A, "axis").contribution == 1
    assert match_terms(terms, "object", A).score == 1


def test_redundant_value_path_does_not_charge_a_named_constraint_twice():
    space = SemanticSpace(
        [
            Concept("root", scale=0.5),
            Concept("object", {"root"}, scale=0.25),
            Concept("axis", scale=0.5),
            Concept("mid", {"axis"}, scale=0.5),
            Concept("a", {"mid", "axis"}),
            Concept("named", {"object"}, attributes={"axis": {"a"}}),
        ]
    )
    redundant = A.modified("axis", "mid")
    for term in (A, redundant):
        assert space.relative_scale(term.materialize(1), "object") == 0.25
    terms = TurnProjections(space)
    for left, right in ((A, "named"), ("named", A)):
        assert match_terms(terms, left, right).contribution == 1


def test_self_binding_matches_a_bound_value_once_and_only_on_its_axis():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.5),
                Concept("object", {"root"}),
                Concept("axis", scale=0.25),
                Concept("a", {"axis"}, attributes={"axis": {"a"}}),
                Concept("other"),
            ]
        )
    )
    assert match_terms(terms, "a", A).score == 1
    assert match_terms(terms, A, "a").score == pytest.approx(0.5)
    assert match_terms(terms, A, "a", "axis").score == 1
    assert (
        match_terms(terms, "a", Composition({"object"}).modified("other", "a")).score
        == 0.25
    )
    assert match_terms(terms, "a", A).contribution == 1


def test_color_property_matches_the_same_color_in_a_compound():
    terms = TurnProjections(load_knowledge("datasets/spatial-world").space)
    red = Composition({"cup"}).modified("color_value", "red")
    blue = Composition({"cup"}).modified("color_value", "blue")
    assert match_terms(terms, "red_property", red).contribution > 0
    assert match_terms(terms, "red_property", blue).contribution == pytest.approx(0.08)
    assert match_terms(terms, "red_property", red, "color_value").score == 1


def test_unscaled_value_cannot_gain_weight_by_subdividing_a_calibrated_path():
    def compare(scales):
        terms = TurnProjections(
            SemanticSpace(
                [
                    Concept("root", scale=scales.get("root", 0.5)),
                    Concept("middle", {"root"}, scale=0.5),
                    Concept("object", set(scales)),
                    Concept("axis"),
                    Concept("a", {"axis"}),
                    Concept("b", {"axis"}),
                ]
            )
        )
        return match_terms(terms, A, B)

    assert compare({"root": 0.25}) == compare({"middle": 0.5})


def test_independent_paths_remain_ambiguous_for_scale_derivation():
    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis", scale=0.5),
            Concept("left", {"axis"}, scale=0.25),
            Concept("right", {"axis"}, scale=0.5),
            Concept("a", {"left", "right"}),
        ]
    )
    assert space.relative_scale(A.materialize(1), "object") is None


def test_orthogonal_value_supplies_resolution_but_no_agreement():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.125),
                Concept("object", {"root"}),
                Concept("axis", scale=0.5),
                Concept("a", {"axis"}),
                Concept("b", {"axis"}),
                Concept("other", scale=0.25),
                Concept("detail", {"other"}),
            ]
        )
    )
    # Three shared bits, one requested, two orthogonal, two unrelated.
    extra = Composition({"object"}).modified("other", "detail")
    cases = [
        ("object", 0.5, 3 / 4),
        (B, 0.5, 1),
        (extra, 0.5, 3 / 4),
        (B.modified("other", "detail"), 0.5, 1),
        (A.modified("other", "detail"), 1, 1),
    ]
    for candidate, affinity, specificity in cases:
        fit = match_terms(terms, A, candidate)
        assert fit.score == pytest.approx(affinity)
        assert fit.specificity == pytest.approx(specificity)
        assert fit.contribution == pytest.approx(affinity * specificity)
    assert match_terms(terms, B, A).score == 0.5
    assert match_terms(terms, B, A, "axis").score == 0.5
    assert match_terms(terms, A, B, "axis").specificity == 1


def test_actual_world_distinguishes_a_different_color_from_missing_color():
    terms = TurnProjections(load_knowledge("datasets/spatial-world").space)
    red = Composition({"cup"}).modified("color_value", "red")
    blue = Composition({"cup"}).modified("color_value", "blue")
    light = Composition({"cup"}).modified("weight", "light_weight")
    missing = match_terms(terms, red, "cup")
    conflict = match_terms(terms, red, blue)
    unrelated = match_terms(terms, red, light)
    assert conflict.score < missing.score == unrelated.score
    assert conflict.specificity == missing.score == 1
    cup_bits = -log2(0.2 * 0.5 * 0.5 * 0.001)
    # Mobility and color share the prefix to attribute.
    owner_bits = -log2(0.2 * 0.2 * 0.2) - log2(0.2 * 0.05)
    known = cup_bits + owner_bits
    assert missing.specificity == pytest.approx(known / (known - log2(0.08)))
    assert unrelated == missing
    assert conflict.contribution < unrelated.contribution
    assert match_terms(terms, "cup", red).score == 1


def test_more_specific_value_satisfies_requested_value_without_repeating_ancestors():
    for labels in ({"a"}, {"a", "axis"}):
        terms = TurnProjections(
            SemanticSpace(
                [
                    Concept("root", scale=0.5),
                    Concept("object", {"root"}),
                    Concept("axis", scale=0.5),
                    Concept("a", {"axis"}, scale=0.25),
                    Concept("fine", labels),
                ]
            )
        )
        detail = Composition({"object"}).modified("axis", "fine")
        broad = match_terms(terms, A, detail)
        assert broad.score == 1
        assert broad.specificity == 1
        assert match_terms(terms, detail, A).score == 0.25
        assert match_terms(terms, A, detail, "axis").score == 1


def test_unscaled_orthogonal_and_missing_values_supply_no_agreement():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.5),
                Concept("object", {"root"}),
                Concept("axis"),
                Concept("a", {"axis"}),
                Concept("b", {"axis"}),
                Concept("other"),
                Concept("detail", {"other"}),
            ]
        )
    )
    missing = match_terms(terms, A, "object")
    conflict = match_terms(terms, A, B)
    unrelated = Composition({"object"}).modified("other", "detail")
    assert conflict.score == missing.score == match_terms(terms, A, unrelated).score
    assert match_terms(terms, A, B, "axis").contribution == 0.5


@pytest.mark.parametrize("scales", [{}, {"root": 0.2}])
def test_unscaled_property_uses_same_constraints_for_named_and_formed_terms(scales):
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=scales.get("root")),
                Concept("object", {"root"}),
                Concept("axis"),
                Concept("a", {"axis"}),
                Concept("b", {"axis"}),
                Concept("named", {"object"}, attributes={"axis": {"a"}}),
            ]
        )
    )
    for left, right in ((A, "named"), ("named", A)):
        assert match_terms(terms, left, right).score == 1
        for candidate in ("object", B):
            assert match_terms(terms, left, candidate) == match_terms(
                terms, right, candidate
            )


def test_known_unit_scale_does_not_trigger_structural_fallback():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root", scale=0.125),
                Concept("object", {"root"}),
                Concept("axis", scale=0.5),
                Concept("a", {"axis"}),
                Concept("other", scale=1),
                Concept("alias", {"other"}),
            ]
        )
    )
    request = A.modified("other", "alias")
    assert match_terms(terms, request, "object") == match_terms(terms, A, "object")


@pytest.mark.parametrize("shared, expected", [(3, 0.5), (2, 0.25), (1, 0.125)])
def test_siblings_share_only_their_common_prefix(shared, expected):
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("object"),
                Concept("axis", scale=2 ** (-shared)),
                Concept("mid", {"axis"}, scale=2 ** (shared - 4)),
                *(Concept(value, {"mid"}) for value in ("a", "b")),
            ]
        )
    )
    assert match_terms(terms, A, B, "axis").score == expected


def test_removal_opposes_only_the_bound_value(terms):
    negative = Composition({"object"}).modified("axis", "a", NEGATED)
    assert match_terms(terms, A, negative).score == pytest.approx(2 ** -(2 * VALUE))
    assert match_terms(terms, negative, A, "axis").score == pytest.approx(0.01)
    assert match_terms(terms, negative, negative, "axis").score == 1
    assert match_terms(terms, A, negative, "root").score == 1
    assert match_terms(terms, negative, "object") == match_terms(terms, A, "object")


def test_extra_value_on_satisfied_field_cannot_offset_another_missing_field():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("object"),
                *(Concept(axis, scale=0.5) for axis in ("axis", "other")),
                Concept("a", {"axis"}),
                Concept("b", {"axis"}),
                Concept("detail", {"other"}),
            ]
        )
    )
    request = A.modified("other", "detail")
    extra = A.modified("axis", "b")
    assert match_terms(terms, request, extra).score == 0.5


def test_inherited_exclusion_can_be_reversed_by_explicit_inclusion(terms):
    terms = TurnProjections(
        SemanticSpace(
            [
                *terms.space.concepts.values(),
                Concept("negative", {"named"}, attributes={"axis": {"a": -1}}),
                Concept("inherited", {"negative"}),
            ]
        )
    )
    restored = Composition({"inherited"}).modified("axis", "a")
    assert match_terms(terms, A, "inherited", "axis").score == pytest.approx(0.01)
    assert match_terms(terms, A, restored, "axis").score == 1


def test_distinct_values_are_not_alternative_paths_to_one_value(terms):
    both = A.modified("axis", "b")
    assert match_terms(terms, both, both).score == 1
    assert match_terms(terms, both, A).score == pytest.approx(2**-VALUE)
    assert match_terms(terms, both, A, "axis").score == pytest.approx(0.1)
    assert match_terms(terms, A, both, "axis").score == 1


def test_signed_fields_follow_the_same_weighted_product_in_both_directions():
    from itertools import product

    import numpy as np

    weights = {"a": 1, "b": 2, "c": 3}
    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis", scale=1),
            *(
                Concept(k + "_family", {"axis"}, scale=2**-bits)
                for k, bits in weights.items()
            ),
            *(Concept(k, {k + "_family"}) for k in weights),
        ]
    )
    projections = TurnProjections(space)
    requests = {}
    for signs in product((-1, 0, 1), repeat=3):
        if not any(signs):
            continue
        term = Composition({"object"})
        for key, sign in zip(weights, signs, strict=True):
            if sign:
                term = term.modified("axis", key, UNION if sign > 0 else NEGATED)
        requests[signs] = term

    def mass(signs):
        return sum(w * abs(v) for w, v in zip(weights.values(), signs, strict=True))

    signs = np.array(list(requests))
    coefficients = np.array(list(weights.values()))
    # Batch all pairs independently of the scalar comparison implementation.
    requested = (abs(signs) * coefficients).sum(axis=1)[:, None]
    shared = ((signs[:, None, :] * signs[None, :, :]) * coefficients).sum(axis=2)
    batched = 2.0 ** -(requested - shared)
    indices = {key: i for i, key in enumerate(requests)}
    for (a, left), (b, right) in product(requests.items(), repeat=2):
        fit = match_terms(projections, left, right, "axis")
        dot = sum(w * x * y for w, x, y in zip(weights.values(), a, b, strict=True))
        assert fit.score == pytest.approx(2 ** -(mass(a) - dot))
        assert fit.score == batched[indices[a], indices[b]]
        assert fit.specificity == pytest.approx(min(1, mass(b) / mass(a)))


def test_negation_reverses_the_entire_value_path_and_preserves_ownership():
    space = SemanticSpace(
        [
            Concept("root", scale=0.5),
            Concept("axis", {"root"}, scale=0.5),
            Concept("mid", {"axis"}, scale=0.5),
            Concept("a", {"mid"}),
            Concept("object"),
            Concept("negative", {"object"}, attributes={"axis": {"a": -1}}),
        ]
    )
    terms = TurnProjections(space)
    negative = space.concepts["negative"].meaning(space.concepts)
    assert negative.coordinates["axis", "axis"] == 1
    assert (
        negative.coordinates["axis", "mid"] == negative.coordinates["axis", "a"] == -1
    )
    for value in (
        "negative",
        1,
        Composition({"object"}).modified("axis", "a", NEGATED),
    ):
        fit = match_terms(terms, A, value, "axis", resolve=FixedMeaning(negative))
        assert fit.score == 1 / 16
        assert fit.specificity == 1


def test_opposite_values_cancel_only_the_shared_component():
    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis", scale=0.5),
            Concept("mid", {"axis"}, scale=0.5),
            *(Concept(k, {"mid"}) for k in ("a", "b")),
            Concept(
                "mixed",
                {"object"},
                attributes={"axis": {"a": 1, "b": -1}},
            ),
        ]
    )
    terms = TurnProjections(space)
    meaning = space.concepts["mixed"].meaning(space.concepts)
    assert ("axis", "mid") not in meaning.coordinates
    assert match_terms(terms, A, "mixed", "axis").score == 0.5
    assert match_terms(terms, B, "mixed", "axis").score == 1 / 8
    assert match_terms(terms, "mixed", "mixed", "axis").score == 1


def test_calculated_value_does_not_restore_subtracted_ancestry():
    from slang_core.models.semantic import evaluate

    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis", scale=0.5),
            Concept("mid", {"axis"}, scale=0.5),
            Concept("a", {"mid"}),
            Concept("parent", attributes={"axis": {"mid"}}),
            Concept("leaf", attributes={"axis": {"a"}}),
        ]
    )
    terms = TurnProjections(space)
    delta = next(
        evaluate(
            ("add", "left", ("multiply", "right", -1)),
            left=space.concepts["leaf"].meaning(space.concepts),
            right=space.concepts["parent"].meaning(space.concepts),
        )
    )
    assert ("axis", "mid") not in delta.coordinates

    def compare(term):
        return match_terms(terms, term, 1, "axis", resolve=FixedMeaning(delta))

    assert compare("parent").score == 0.5
    assert compare("leaf").score == 0.5
    assert compare("leaf").specificity == 0.5
