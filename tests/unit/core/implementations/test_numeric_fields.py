from slang_core import execute
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.memory import Memory
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import (
    Composition,
    Concept,
    SemanticVector,
    TurnProjections,
    match_terms,
)


def memory():
    concepts = [
        Concept("field", scale=0.5),
        Concept("value", {"field"}),
        Concept("other", {"field"}),
        Concept("item", attributes={"field": {"value": 1}}),
    ]
    heap = ConceptHeap({c.id: c for c in concepts})
    state = Memory(heap)
    with heap.temporary():
        ref = heap.create(Composition({"item"}))
        heap.commit({(ref, "field"): "value"})
    return state, ref


def apply(state, ref, expression, operand=None):
    return execute(
        state, (Interpretation.of(BoundOperation(expression, ref, "field", operand)),)
    )


def test_fractional_and_unbounded_fields_survive_updates():
    state, ref = memory()
    apply(state, ref, ("multiply", "current", 0.5))
    assert state.heap.field(ref, "field").coordinates == {"value": 0.5}
    assert state.heap.observed_attributes(ref, {}) == {"field": {"value": 0.5}}
    apply(state, ref, ("add", "current", ("multiply", "input", 2)), "value")
    assert state.heap.field(ref, "field").coordinates == {"value": 2.5}
    apply(state, ref, ("multiply", "current", -1))
    assert state.heap.field(ref, "field").coordinates == {"value": -2.5}
    apply(state, ref, ("add", "current", ("multiply", "input", 3)), "value")
    assert state.heap.field(ref, "field").coordinates == {"value": 0.5}


def test_numeric_conflict_preserves_independent_worlds_after_convergence():
    state, ref = memory()
    apply(state, ref, ("union", "current", ("multiply", "input", -0.5)), "value")
    assert sorted(
        state.heap.field(ref, "field", p).coordinates["value"]
        for p, _ in state.worlds()
    ) == [-0.5, 1]
    apply(state, ref, ("multiply", "current", 0))
    assert len(state.branches) == 2
    assert all(
        not state.heap.field(ref, "field", p).coordinates for p, _ in state.worlds()
    )
    apply(state, ref, ("add", "current", ("multiply", "input", 2)), "value")
    assert len(state.branches) == 2
    assert all(
        state.heap.field(ref, "field", p).coordinates == {"value": 2}
        for p, _ in state.worlds()
    )


def test_composition_preserves_fraction_and_empty_override():
    state, _ = memory()
    term = Composition({"item"}).modified("field", "value", ("multiply", "input", 0.25))
    assert (
        term.materialize("formed")
        .meaning(state.heap.space.concepts)
        .coordinates["field", "value"]
        == 0.25
    )
    empty = term.modified("field", None, ("multiply", "current", 0))
    assert (
        empty.materialize("formed").signed_properties(state.heap.space.concepts) == {}
    )
    assert "field" in empty.materialize("formed").attributes


def test_comparison_keeps_numeric_attribute_strength():
    state, _ = memory()
    terms = TurnProjections(state.heap.space)
    full = Composition({"item"}).modified("field", "value")
    half = Composition({"item"}).modified("field", "value", ("multiply", "input", 0.5))
    named = Concept("half", {"item"}, attributes={"field": {"value": 0.5}})
    from slang_core.models.semantic import SemanticSpace

    space = SemanticSpace([*state.heap.space.concepts.values(), named])
    terms = TurnProjections(space)
    assert match_terms(terms, full, half, "field") == match_terms(
        terms, full, "half", "field"
    )
    assert (
        match_terms(terms, full, half, "field").score
        < match_terms(terms, full, full, "field").score
    )


def test_numeric_result_remains_a_valid_comparison_input():
    state, ref = memory()
    apply(state, ref, ("multiply", "left", 2))
    address = state.heap.read(ref, "field")
    meaning = state.heap.meaning(address)
    assert meaning.coordinates["value"] == 2
    fit = match_terms(TurnProjections(state.heap.space), "value", meaning)
    assert 0 <= fit.score <= 1


def test_inherited_coefficients_agree_between_concepts_and_memory():
    state, _ = memory()
    concepts = dict(state.heap.space.concepts) | {
        "half": Concept("half", {"item"}, attributes={"field": {"value": 0.5}}),
        "opposite": Concept(
            "opposite", {"item"}, attributes={"field": {"value": -2.5}}
        ),
        "inherited": Concept("inherited", {"opposite"}),
    }
    heap = ConceptHeap(concepts)
    for name, weight in (("half", 0.5), ("opposite", -2.5), ("inherited", -2.5)):
        assert heap.field(name, "field").coordinates == {"value": weight}
        assert concepts[name].signed_properties(concepts) == {
            ("field", "value"): weight
        }


def test_resolving_numeric_fields_preserves_all_references_and_coefficients():
    state, ref = memory()
    state.heap.commit({(ref, "field"): SemanticVector({"value": 0.5, "other": -2})})
    expected = {}
    for name, weight in (("value", 0.5), ("other", -2)):
        for key, value in state.heap.meaning(name).coordinates.items():
            expected[key] = expected.get(key, 0) + weight * value
    apply(state, ref, ("multiply", "left", 1))
    result = state.heap.meaning(state.heap.read(ref, "field"))
    assert result.coordinates == expected


def test_named_and_resolved_numeric_fields_have_same_comparison():
    state, _ = memory()
    concepts = dict(state.heap.space.concepts) | {
        "half": Concept("half", {"item"}, attributes={"field": {"value": 0.5}}),
    }
    heap = ConceptHeap(concepts)
    terms = TurnProjections(heap.space)
    assert match_terms(terms, "item", "half", "field") == match_terms(
        terms, "item", heap.meaning("half"), "field"
    )


def test_reference_coefficients_use_shared_magnitude_in_comparison():
    from slang_core.models.semantic import SemanticSpace

    space = SemanticSpace(
        [
            Concept("root", scale=0.125),
            Concept("item", {"root"}),
            Concept("link"),
            Concept("full", attributes={"link": {"item": 1}}),
            Concept("half", attributes={"link": {"item": 0.5}}),
            Concept("negative", attributes={"link": {"item": -2}}),
        ]
    )
    terms = TurnProjections(space)
    assert match_terms(terms, "half", "half", "link").contribution == 1
    assert match_terms(terms, "half", "full", "link").contribution == 1
    assert match_terms(terms, "half", "negative", "link").contribution == 2**-3
    assert match_terms(terms, "full", "half", "link").score == 2**-1.5


def test_zero_override_is_preserved_by_a_later_modification():
    state, _ = memory()
    concepts = state.heap.space.concepts
    (cleared,) = Composition({"item"}).modifications(
        "field", None, ("multiply", "current", 0), concepts=concepts
    )
    (updated,) = cleared.modifications("field", "other", concepts=concepts)
    assert updated.materialize("formed").signed_properties(concepts) == {
        ("field", "other"): 1
    }


def test_resolved_expression_does_not_broadcast_over_unused_current_value():
    state, ref = memory()
    apply(state, ref, ("add", "right", 1), "other")
    result = state.heap.meaning(state.heap.read(ref, "field"))
    assert result.coordinates == {
        key: value + 1 for key, value in state.heap.meaning("other").coordinates.items()
    }
    assert "value" not in result.coordinates
