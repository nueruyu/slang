import pytest
from slang_core.semantic import (
    Composition,
    Concept,
    SemanticSpace,
    TurnProjections,
    match_terms,
)


@pytest.fixture
def terms():
    return TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("object", {"root"}, scales={"root": 0.125}),
                Concept("field"),
                Concept("value", {"field"}, scales={"field": 0.5}),
                Concept("open", {"object"}, attributes={"field": set()}),
                Concept("child", {"open"}),
                Concept("named", {"open"}, attributes={"field": {"value"}}),
            ]
        )
    )


REQUEST = Composition({"object"}).modified("field", "value")


@pytest.mark.parametrize("request_term", [REQUEST, "named"])
def test_unset_omits_only_the_unanswered_field_from_affinity(terms, request_term):
    missing = match_terms(terms, request_term, "object")
    assert missing.score == 0.75
    assert missing.specificity == 0.75
    for target in ("open", "child", Composition({"child"})):
        fit = match_terms(terms, request_term, target)
        assert fit.score == 1
        assert fit.specificity == 0.75
        assert match_terms(terms, target, request_term).contribution == 1


def test_empty_override_masks_a_value_but_a_removal_opposes_it(terms):
    def compare(values):
        return match_terms(
            terms, REQUEST, "named", candidate_attributes={"field": values}
        )

    assert compare({}) == match_terms(terms, REQUEST, "open")
    assert compare({}).score == 1
    assert compare({"value": False}).score == 0.5
    assert compare({"value": True}).contribution == 1


def test_unset_only_request_has_no_positive_or_negative_evidence(terms):
    fit = match_terms(terms, REQUEST, "open", "field")
    assert fit.score == 1
    assert fit.specificity == fit.contribution == 0
    assert match_terms(terms, REQUEST, "object", "field").score == 0


def test_unset_relation_leaves_the_referenced_description_unresolved(terms):
    linked = Composition({"object"}).modified("field", "object")
    fit = match_terms(terms, linked, "child")
    assert fit.score == 1
    assert fit.specificity == 0.5
    assert match_terms(terms, linked, "object").score == 0.5


def test_memory_keeps_inherited_declaration_across_branch_updates(terms):
    from slang_core.inference._references import remembered_fit
    from slang_core.memory import ConceptHeap

    heap = ConceptHeap(terms.space.concepts)
    with heap.temporary():
        instance = heap.create(Composition({"child"}))
        for subject in ("child", instance):
            key = (subject, "field")
            assert heap.has_attribute(subject, "field")
            baseline = remembered_fit(terms, heap, REQUEST, subject, {})
            assert baseline == match_terms(terms, REQUEST, "open")
            assert (
                remembered_fit(
                    terms, heap, REQUEST, subject, {key: "value"}
                ).contribution
                == 1
            )
            assert remembered_fit(terms, heap, REQUEST, subject, {}) == baseline


def test_unset_reaches_field_ownership_and_counts_each_inherited_step_once():
    terms = TurnProjections(
        SemanticSpace(
            [
                Concept("root"),
                Concept("attribute", {"root"}, scales={"root": 0.5}),
                *(
                    Concept(k, {"attribute"}, scales={"attribute": 0.5})
                    for k in ("a", "b")
                ),
                *(Concept(k + "1", {k}, scales={k: 0.5}) for k in ("a", "b")),
                Concept("open", attributes={"a": set(), "b": set()}),
                Concept("defined", attributes={"a": {"a1"}, "b": {"b1"}}),
                Concept("absent"),
            ]
        )
    )
    fit = match_terms(terms, "defined", "open")
    assert fit.score == 1
    assert fit.specificity == fit.contribution == 3 / 5
    assert match_terms(terms, "defined", "open", "a").specificity == 2 / 3
    missing = match_terms(terms, "defined", "absent")
    assert missing.score == missing.specificity == 0
