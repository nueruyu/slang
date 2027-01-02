import pytest
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.semantic import Concept, SemanticVector


def test_temporary_scope_promotes_transitive_references_and_collects_cycles():
    vector = SemanticVector({})
    concepts = {k: Concept(k, vector) for k in ("a", "b", "key")}
    heap = ConceptHeap(concepts)
    with heap.temporary():
        x, y, unused = (heap.allocate(vector) for _ in range(3))
        heap.commit({("a", "key"): x, (x, y): y, (y, "key"): x})
    with pytest.raises(KeyError):
        heap.meaning(unused)
    heap.commit({("b", "key"): x, ("a", "key"): None})
    assert heap.read(x, y) == y
    assert heap.meaning(y) is vector
    assert ConceptHeap(concepts).read("b", "key") is None
    heap.commit({("b", "key"): None})
    for address in (x, y):
        with pytest.raises(KeyError):
            heap.meaning(address)


def test_invalid_patch_is_atomic_and_temporary_ids_are_never_reused():
    heap = ConceptHeap({"a": Concept("a", SemanticVector({}))})
    with pytest.raises(KeyError), heap.temporary():
        x = heap.allocate(heap.meaning("a"))
        heap.commit({("a", "a"): x, (x, "a"): "missing"})
    assert heap.read("a", "a") is None
    with heap.temporary():
        assert x != heap.allocate(heap.meaning("a"))


def test_static_keys_values_and_external_roots_retain_independent_references(
    monkeypatch,
):
    vector = SemanticVector({})
    heap = ConceptHeap({k: Concept(k, vector) for k in ("a", "b", "key")})
    with heap.temporary():
        x = heap.allocate(vector)
        heap.commit({("a", x): x, ("b", "key"): x})
    with monkeypatch.context() as patch:
        from slang_core.implementations.storage._addresses import ConceptAddresses

        patch.setattr(
            ConceptAddresses,
            "_collect",
            lambda self: pytest.fail("unrelated static write"),
        )
        heap.commit({("a", "key"): "b"})
    heap.commit({("a", x): "a", ("b", "key"): None})
    assert heap.meaning(x) is vector
    heap.commit({("a", x): None}, roots=[x])
    assert heap.meaning(x) is vector
    heap.commit({})
    with pytest.raises(KeyError):
        heap.meaning(x)


def test_removing_a_dynamic_edge_collects_only_its_unreachable_descendants():
    vector = SemanticVector({})
    heap = ConceptHeap({"a": Concept("a", vector)})
    with heap.temporary():
        child = heap.allocate(vector)
        parent = heap.derive(vector, {"a": child})
        heap.commit({("a", "a"): parent})
    heap.commit({(parent, "a"): "a"})
    assert heap.meaning(parent) is vector
    with pytest.raises(KeyError):
        heap.meaning(child)


def test_calculation_evidence_keeps_a_dynamic_operand_only_while_needed():
    from slang_core.models.memory import Calculation

    heap = ConceptHeap({key: Concept(key) for key in ("item", "axis")})
    vector = SemanticVector({})
    with heap.temporary():
        operand = heap.allocate(vector)
        evidence = Calculation(("add", "left", "right"), operand)
        result = heap.allocate(vector, calculation=evidence)
        heap.commit({("item", "axis"): result})
    assert heap.matches(result, evidence)
    assert heap.meaning(operand) == vector
    heap.commit({("item", "axis"): None})
    assert not heap.matches(result, evidence)
    with pytest.raises(KeyError):
        heap.meaning(operand)
