import pytest
from slang_core.relational import Operation, ResultKind, Shape, Slot


def test_operation_result_is_independent_of_lexical_names():
    shape = Shape("f", declared_slots=(Slot("after", "x"),), result=0)
    op = Operation(ResultKind.EXPRESSION, 0, action="include")
    op.validate(shape, {"axis"})
    assert op.result_kind is ResultKind.EXPRESSION
    with pytest.raises(ValueError, match="set update"):
        Operation(
            ResultKind.EXPRESSION, predicate=0, transforms=(("include", "assign"),)
        ).validate(shape, {"axis"})
    with pytest.raises(ValueError, match="Composition"):
        op.validate(Shape("f", declared_slots=shape.slots), {"axis"})


def test_exact_construction_survives_state_changes_and_expires_with_last_reference():
    from slang_core.memory import ConceptHeap
    from slang_core.semantic import Composition, Concept, SemanticVector

    concepts = {
        name: Concept(name, SemanticVector(coords))
        for name, coords in {
            "x": {"object": 1},
            "object": {},
            "a": {"axis": 0.4},
            "b": {"axis": 0.4},
            "axis": {},
        }.items()
    }
    heap = ConceptHeap(concepts)
    a = Composition(frozenset({"x"})).modified("axis", "a")
    b = Composition(frozenset({"x"})).modified("axis", "b")
    with heap.temporary():
        first = heap.compose(a)
        assert first == heap.compose(a)
        second = heap.compose(b)
        assert first != second
        for address, value in ((first, "a"), (second, "b")):
            assert heap.meaning(address).coordinates == {
                address: 1, "x": 1, "object": 1, ("axis", value): 1, ("axis", "axis"): 0.4
            }
        heap.commit({(first, "axis"): "b"})
    assert heap.origin(first) == a
    assert heap.lookup(b) is None
    assert heap.instances("x") == (first,)
    assert heap.read("x", "axis") is None
    heap.commit({(first, "axis"): None})
    assert heap.instances("x") == ()
    with pytest.raises(KeyError):
        heap.meaning(first)


def test_modifiers_are_canonical_and_do_not_overwrite_each_other():
    from slang_core.semantic import Composition

    x = Composition(frozenset({"x"}))
    a = x.modified("a", "v")
    assert a == a.modified("a", "v")
    assert a.modified("b", "w") == x.modified("b", "w").modified("a", "v")
    assert a.modified("a", "w") == x.modified("a", "w").modified("a", "v")


def test_membership_maps_preserve_scope_without_matching_the_wrappers():
    from slang_core.relational import compose_action

    first = Operation(
        ResultKind.EXPRESSION, predicate=0, transforms=(("include", "remove"),)
    )
    second = Operation(
        ResultKind.EXPRESSION, predicate=1, transforms=(("remove", "include"),)
    )
    assert compose_action("assign", (first,)) == "remove"
    assert compose_action("assign", (first, second)) == "assign"
    assert compose_action("include", (first, second)) == "include"
    assert compose_action("assign", (first, first)) is None
    change_scope = Operation(
        ResultKind.STATEMENT, predicate=0, transforms=(("assign", "include"),)
    )
    assert compose_action("assign", (change_scope, first, second)) == "include"
