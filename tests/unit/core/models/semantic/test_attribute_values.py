"""A value has the same inheritance rules regardless of where it is held."""

import pytest
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.semantic import Attributes, Composition, Concept, SemanticVector


def definitions():
    return {
        c.id: c
        for c in (
            Concept("field"),
            Concept("value", {"field"}),
            Concept("other", {"field"}),
            Concept("base", attributes={"field": {"value": 0.5}}),
        )
    }


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, {"value": 0.5}),
        ({"field": {}}, {"value": 0.5}),
        ({"field": {"value": 0}}, {}),
        ({"field": {"value": -2}}, {"value": -2}),
        ({"field": {"other": 0.25}}, {"value": 0.5, "other": 0.25}),
    ],
)
def test_named_formed_and_stored_values_share_inheritance(fields, expected):
    concepts = definitions()
    named = Concept("named", {"base"}, attributes=fields)
    formed = Composition({"base"}, fields).materialize("formed")
    concepts[named.id] = named
    heap = ConceptHeap(concepts)
    assert isinstance(named.attributes, Attributes)
    assert isinstance(formed.attributes, Attributes)
    assert named.resolved_attributes(concepts).field("field").coordinates == expected
    assert formed.resolved_attributes(concepts).field("field").coordinates == expected
    assert heap.field("named", "field").coordinates == expected


def test_reading_a_formed_value_never_reexecutes_its_operation(monkeypatch):
    import slang_core.models.semantic._composition as module

    concepts = definitions()
    (formed,) = Composition({"base"}).modifications(
        "field", "value", ("add", "current", "input"), concepts=concepts
    )

    def unexpected(*args, **kwargs):
        pytest.fail("Reading an existing value must not execute an expression")

    monkeypatch.setattr(module, "evaluate", unexpected)
    assert formed.attributes["field"] == {"value": 1.5}
    assert formed.materialize("formed").signed_properties(concepts) == {
        ("field", "value"): 1.5
    }
    assert hash(formed) == hash(Composition({"base"}, {"field": {"value": 1.5}}))


def test_branch_override_replaces_a_field_without_changing_other_worlds():
    concepts = definitions()
    concepts["child"] = Concept("child", {"base"})
    heap = ConceptHeap(concepts)
    positive = {("base", "field"): SemanticVector({"other": 2})}
    negative = {("base", "field"): SemanticVector({"value": -0.5})}
    assert heap.field("child", "field", positive).coordinates == {"other": 2}
    assert heap.field("child", "field", negative).coordinates == {"value": -0.5}
    assert heap.field("child", "field").coordinates == {"value": 0.5}
    assert (
        heap.field("child", "field", {("base", "field"): frozenset()}).coordinates == {}
    )


def test_attribute_values_are_immutable_and_do_not_alias_input():
    source = {"field": {"value": 0.5}}
    values = Attributes(source)
    source["field"]["value"] = -2
    assert values["field"] == {"value": 0.5}
    with pytest.raises(TypeError):
        values["field"]["value"] = 1


@pytest.mark.parametrize(
    "factory",
    [
        lambda fields: Concept("named", attributes=fields),
        lambda fields: Composition({"base"}, fields),
    ],
)
def test_named_and_formed_values_reject_a_string_instead_of_a_field(factory):
    with pytest.raises(ValueError, match="attribute values"):
        factory({"field": "value"})


@pytest.mark.parametrize("weight", [-2.5, -0.5, 0, 0.5, 2.5])
def test_comparison_preserves_coefficients_in_named_and_evaluated_values(weight):
    from slang_core.models.semantic import SemanticSpace, TurnProjections, match_terms

    concepts = definitions()
    concepts["field"] = Concept("field", scale=0.25)
    concepts["named"] = Concept(
        "named", {"base"}, attributes={"field": {"value": weight}}
    )
    space = SemanticSpace(list(concepts.values()))
    terms = TurnProjections(space)
    numeric = concepts["named"].meaning(concepts)
    for query in ("base", "named", "value"):
        for axis in (None, "field"):
            assert match_terms(terms, query, "named", axis) == match_terms(
                terms, query, numeric, axis
            )
