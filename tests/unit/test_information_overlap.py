from math import log2

import pytest
from slang_core.semantic import (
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
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.005}),
                Concept("axis"),
                Concept("a", {"axis"}, scales={"axis": 0.1}),
                Concept("b", {"axis"}, scales={"axis": 0.1}),
                Concept("named", {"object"}, attributes={"axis": {"a"}}),
                Concept(
                    "declared",
                    {"object"},
                    attributes={"axis": {"a"}},
                    scales={"object": 0.1},
                ),
                Concept(
                    "narrow",
                    {"object"},
                    attributes={"axis": {"a"}},
                    scales={"object": 0.05},
                ),
            ]
        )
    )


A = Composition({"object"}).modified("axis", "a")
B = Composition({"object"}).modified("axis", "b")
BASE = -log2(0.005)
VALUE = -log2(0.1)


@pytest.mark.parametrize("term", [A, "named", "declared"])
def test_missing_and_conflicting_values(terms, term):
    forward = match_terms(terms, "object", term)
    reverse = match_terms(terms, term, "object")
    conflict = match_terms(terms, term, B)
    assert forward.score == 1
    assert forward.contribution == 1
    assert reverse.specificity == pytest.approx(BASE / (BASE + VALUE))
    assert reverse.score == pytest.approx(BASE / (BASE + VALUE))
    assert conflict.contribution == pytest.approx(BASE / (BASE + VALUE))
    assert match_terms(terms, term, A).contribution == 1
    assert match_terms(terms, term, B, "axis").contribution == 0
    assert match_terms(terms, term, B, "root").contribution == 1


def test_residual(terms):
    assert match_terms(terms, "narrow", A).contribution == pytest.approx(
        ((BASE + VALUE) / (BASE + VALUE + 1)) ** 2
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
                Concept("root"),
                Concept("mid", {"root"}, scales={"root": 0.25}),
                Concept("child", labels, scales={"mid": 0.5}),
                Concept("extra"),
            ]
        )
        assert match_terms(TurnProjections(space), "mid", "child").contribution == 1


def test_selected_axis_retains_its_own_information_without_other_branches():
    projections = TurnProjections(load_knowledge("datasets/spatial-world").space)
    spatial = -log2(0.2)
    location = -log2(0.5 * 0.05)
    fit = match_terms(projections, "at", "cup", "spatial")
    assert fit.score == pytest.approx(spatial / (spatial + location))
    assert fit.specificity == 1
    for axis in ("cup", "spatial"):
        assert match_terms(projections, axis, axis, axis).contribution == 1
    red = Composition({"cup"}).modified("color_value", "red")
    assert match_terms(projections, "cup", red, "cup").contribution == 1


def test_inherited_strength_follows_each_link_and_keeps_the_strongest_path():
    space = SemanticSpace(
        [
            Concept("root"),
            Concept("weak", SemanticVector({"root": 0.1}), scales={"root": 0.5}),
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
    assert match_terms(terms, "child", "weak").score == 1
    assert match_terms(terms, "weak", "child").score == pytest.approx(0.8)


def test_unscaled_value_is_observed_even_beside_calibrated_information():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.5}),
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
    assert match_terms(terms, A, B, "axis").score == 0
    assert match_terms(terms, A, A, "axis").contribution == 0
    assert match_terms(terms, "object", A).score == 1


def test_redundant_value_path_does_not_charge_a_named_constraint_twice():
    space = SemanticSpace(
        [
            Concept("root"),
            Concept("object", {"root"}, scales={"root": 0.5}),
            Concept("axis"),
            Concept("mid", {"axis"}, scales={"axis": 0.5}),
            Concept("a", {"mid", "axis"}, scales={"mid": 0.5, "axis": 0.25}),
            Concept(
                "named", {"object"}, attributes={"axis": {"a"}}, scales={"object": 0.25}
            ),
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
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.5}),
                Concept("axis"),
                Concept(
                    "a", {"axis"}, attributes={"axis": {"a"}}, scales={"axis": 0.25}
                ),
                Concept("other"),
            ]
        )
    )
    assert match_terms(terms, "a", A).score == 1
    assert match_terms(terms, A, "a").score == pytest.approx(2 / 3)
    assert match_terms(terms, A, "a", "axis").score == 1
    assert (
        match_terms(terms, "a", Composition({"object"}).modified("other", "a")).score
        == 0
    )
    assert match_terms(terms, "a", A).contribution == 1


def test_color_property_matches_the_same_color_in_a_compound():
    terms = TurnProjections(load_knowledge("datasets/spatial-world").space)
    red = Composition({"cup"}).modified("color_value", "red")
    blue = Composition({"cup"}).modified("color_value", "blue")
    assert match_terms(terms, "red_property", red).contribution > 0
    assert match_terms(terms, "red_property", blue).contribution == 0
    assert match_terms(terms, "red_property", red, "color_value").score == 1


def test_unscaled_value_cannot_gain_weight_by_subdividing_a_calibrated_path():
    def compare(scales):
        terms = TurnProjections(
            SemanticSpace(
                [
                    Concept("root"),
                    Concept("middle", {"root"}, scales={"root": 0.5}),
                    Concept("object", set(scales), scales=scales),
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
            Concept("axis"),
            Concept("left", {"axis"}, scales={"axis": 0.5}),
            Concept("right", {"axis"}, scales={"axis": 0.25}),
            Concept("a", {"left", "right"}, scales={"left": 0.25, "right": 0.5}),
        ]
    )
    assert space.relative_scale(A.materialize(1), "object") is None


def test_orthogonal_value_supplies_resolution_but_no_agreement():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.125}),
                Concept("axis"),
                Concept("a", {"axis"}, scales={"axis": 0.5}),
                Concept("b", {"axis"}, scales={"axis": 0.25}),
                Concept("other"),
                Concept("detail", {"other"}, scales={"other": 0.25}),
            ]
        )
    )
    # Three shared bits, one requested, two orthogonal, two unrelated.
    extra = Composition({"object"}).modified("other", "detail")
    cases = [
        ("object", 3 / 4, 3 / 4),
        (B, 3 / 4, 1),
        (extra, 3 / 4, 3 / 4),
        (B.modified("other", "detail"), 3 / 4, 1),
        (A.modified("other", "detail"), 1, 1),
    ]
    for candidate, affinity, specificity in cases:
        fit = match_terms(terms, A, candidate)
        assert fit.score == pytest.approx(affinity)
        assert fit.specificity == pytest.approx(specificity)
        assert fit.contribution == pytest.approx(affinity * specificity)
    assert match_terms(terms, B, A).score == 3 / 5
    assert match_terms(terms, B, A, "axis").score == 0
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
    cup_bits = -log2(0.01 * 0.5 * 0.2) + 1
    # Both fields share the attribute hierarchy only within their own paths.
    owner_bits = -log2(0.2**3) - log2(0.2**2)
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
                    Concept("root"),
                    Concept("object", {"root"}, scales={"root": 0.5}),
                    Concept("axis"),
                    Concept("a", {"axis"}, scales={"axis": 0.5}),
                    Concept("fine", labels, scales={"a": 0.25}),
                ]
            )
        )
        detail = Composition({"object"}).modified("axis", "fine")
        broad = match_terms(terms, A, detail)
        assert broad.score == 1
        assert broad.specificity == 1
        assert match_terms(terms, detail, A).score == 0.5
        assert match_terms(terms, A, detail, "axis").score == 1


def test_unscaled_orthogonal_and_missing_values_supply_no_agreement():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.5}),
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
    assert match_terms(terms, A, B, "axis").contribution == 0


@pytest.mark.parametrize("scales", [{}, {"root": 0.2}])
def test_unscaled_property_uses_same_constraints_for_named_and_formed_terms(scales):
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales=scales),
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
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.125}),
                Concept("axis"),
                Concept("a", {"axis"}, scales={"axis": 0.5}),
                Concept("other"),
                Concept("alias", {"other"}, scales={"other": 1}),
            ]
        )
    )
    request = A.modified("other", "alias")
    assert match_terms(terms, request, "object") == match_terms(terms, A, "object")


@pytest.mark.parametrize("shared, expected", [(3, 0.75), (2, 0.5), (1, 0.25)])
def test_siblings_share_only_their_common_prefix(shared, expected):
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("object"),
                Concept("axis"),
                Concept("mid", {"axis"}, scales={"axis": 2**-shared}),
                *(
                    Concept(value, {"mid"}, scales={"mid": 2 ** (shared - 4)})
                    for value in ("a", "b")
                ),
            ]
        )
    )
    assert match_terms(terms, A, B, "axis").score == expected


def test_removal_opposes_only_the_bound_value(terms):
    negative = Composition({"object"}).modified("axis", "a", "remove")
    assert match_terms(terms, A, negative).score == pytest.approx(
        (BASE - VALUE) / (BASE + VALUE)
    )
    assert match_terms(terms, negative, A, "axis").score == -1
    assert match_terms(terms, negative, negative, "axis").score == 1
    assert match_terms(terms, A, negative, "root").score == 1
    assert match_terms(terms, negative, "object") == match_terms(terms, A, "object")


def test_extra_value_on_satisfied_field_cannot_offset_another_missing_field():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("object"),
                *(Concept(axis) for axis in ("axis", "other")),
                Concept("a", {"axis"}, scales={"axis": 0.5}),
                Concept("b", {"axis"}, scales={"axis": 0.5}),
                Concept("detail", {"other"}, scales={"other": 0.5}),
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
                Concept("negative", {"named"}, exclusions={("axis", "a")}),
                Concept("inherited", {"negative"}),
            ]
        )
    )
    restored = Composition({"inherited"}).modified("axis", "a")
    assert match_terms(terms, A, "inherited", "axis").score == -1
    assert match_terms(terms, A, restored, "axis").score == 1


def test_distinct_values_are_not_alternative_paths_to_one_value(terms):
    both = A.modified("axis", "b")
    assert match_terms(terms, both, both).score == 1
    assert match_terms(terms, both, A).score == pytest.approx(
        (BASE + VALUE) / (BASE + 2 * VALUE)
    )
    assert match_terms(terms, both, A, "axis").score == 0.5
    assert match_terms(terms, A, both, "axis").score == 1


def test_signed_fields_follow_the_same_weighted_product_in_both_directions():
    from itertools import product

    weights = {"a": 1, "b": 2, "c": 3}
    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis"),
            *(
                Concept(k, {"axis"}, scales={"axis": 2**-bits})
                for k, bits in weights.items()
            ),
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
                term = term.modified("axis", key, "include" if sign > 0 else "remove")
        requests[signs] = term

    def mass(signs):
        return sum(w * abs(v) for w, v in zip(weights.values(), signs, strict=True))

    for (a, left), (b, right) in product(requests.items(), repeat=2):
        fit = match_terms(projections, left, right, "axis")
        dot = sum(w * x * y for w, x, y in zip(weights.values(), a, b, strict=True))
        assert fit.score == pytest.approx(dot / mass(a))
        assert fit.specificity == pytest.approx(min(1, mass(b) / mass(a)))


def test_negation_reverses_the_entire_value_path_and_preserves_ownership():
    space = SemanticSpace(
        [
            Concept("root"),
            Concept("axis", {"root"}, scales={"root": 0.5}),
            Concept("mid", {"axis"}, scales={"axis": 0.5}),
            Concept("a", {"mid"}, scales={"mid": 0.5}),
            Concept("object"),
            Concept("negative", {"object"}, exclusions={("axis", "a")}),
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
        Composition({"object"}).modified("axis", "a", "remove"),
    ):
        fit = match_terms(terms, A, value, "axis", resolve=lambda _: (negative, None))
        assert fit.score == -1
        assert fit.specificity == 1


def test_opposite_values_cancel_only_the_shared_component():
    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis"),
            Concept("mid", {"axis"}, scales={"axis": 0.5}),
            *(Concept(k, {"mid"}, scales={"mid": 0.5}) for k in ("a", "b")),
            Concept(
                "mixed",
                {"object"},
                attributes={"axis": {"a"}},
                exclusions={("axis", "b")},
            ),
        ]
    )
    terms = TurnProjections(space)
    meaning = space.concepts["mixed"].meaning(space.concepts)
    assert ("axis", "mid") not in meaning.coordinates
    assert match_terms(terms, A, "mixed", "axis").score == 0.5
    assert match_terms(terms, B, "mixed", "axis").score == -0.5
    assert match_terms(terms, "mixed", "mixed", "axis").score == 1


def test_calculated_value_does_not_restore_subtracted_ancestry():
    from slang_core.semantic import combine_values

    space = SemanticSpace(
        [
            Concept("object"),
            Concept("axis"),
            Concept("mid", {"axis"}, scales={"axis": 0.5}),
            Concept("a", {"mid"}, scales={"mid": 0.5}),
            Concept("parent", attributes={"axis": {"mid"}}),
            Concept("leaf", attributes={"axis": {"a"}}),
        ]
    )
    terms = TurnProjections(space)
    delta = combine_values(
        space.concepts["leaf"].meaning(space.concepts),
        space.concepts["parent"].meaning(space.concepts),
        "subtract",
    )
    assert ("axis", "mid") not in delta.coordinates

    def compare(term):
        return match_terms(terms, term, 1, "axis", resolve=lambda _: (delta, None))

    assert compare("parent").score == 0
    assert compare("leaf").score == 0.5
    assert compare("leaf").specificity == 0.5
