import pytest

from slang.semantic import Operation, ResultKind, Shape, Slot


def test_operation_result_is_independent_of_lexical_names():
    shape = Shape("f", declared_slots=(Slot("after", "x"),), result=0)
    op = Operation("compose", 0, "axis")
    op.validate(shape, {"axis"})
    assert op.result_kind is ResultKind.EXPRESSION
    assert Operation("negate").result_kind is ResultKind.EXPRESSION
    assert Operation("apply").result_kind is ResultKind.STATEMENT
    assert Operation("assign").result_kind is ResultKind.STATEMENT
    assert Operation("read").result_kind is ResultKind.QUERY
    assert Operation("bind").result_kind is ResultKind.ROLE
    with pytest.raises(ValueError, match="Composition"):
        op.validate(Shape("f", declared_slots=shape.slots), {"axis"})


def test_exact_construction_survives_state_changes_and_expires_with_last_reference():
    from slang.memory import ConceptHeap
    from slang.semantic import Composition, Concept, SemanticVector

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
    a = Composition("x").modified("axis", "a")
    b = Composition("x").modified("axis", "b")
    with heap.temporary():
        first = heap.compose(a)
        assert first == heap.compose(a)
        second = heap.compose(b)
        assert first != second
        assert (
            heap.meaning(first)
            == heap.meaning(second)
            == SemanticVector({"object": 1, "axis": 0.4})
        )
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
    from slang.semantic import Composition

    x = Composition("x")
    a = x.modified("a", "v")
    assert a == a.modified("a", "v")
    assert a.modified("b", "w") == x.modified("b", "w").modified("a", "v")
    with pytest.raises(ValueError):
        a.modified("a", "w")
