import pytest

from slang.memory import ConceptHeap
from slang.semantic import Concept, SemanticVector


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
