from slang_core.inference import Effect, Interpretation, Observation, observe
from slang_core.memory import ConceptHeap, new_memory
from slang_core.semantic import Concept, Reference


def test_different_occurrences_with_the_same_description_and_a_shared_operand():
    concepts = {k: Concept(k) for k in ("item", "link", "color", "red")}
    concepts["item"] = Concept("item", attributes={"link": set(), "color": set()})
    state = new_memory(ConceptHeap(concepts))
    a, b = (Reference({"item"}, key=(0, n), introduce=True) for n in (0, 1))
    pair = Interpretation.of(
        Effect("assign", a, "link", b), Effect("include", b, "color", "red")
    )
    assert observe(state, Observation((pair,))).published
    left, right = state.heap.instances("item")
    assert left != right
    assert state.heap.read(left, "link") == right
    assert state.heap.read(right, "color") == "red"
    check = Interpretation.of(Effect("read", Reference({"item"}), "link"))
    assert observe(state, Observation((check,))).answer == right


def test_failed_writes_release_fresh_candidates():
    heap = ConceptHeap({k: Concept(k) for k in ("x", "y", "a")})
    reading = Interpretation.of(
        Effect("assign", Reference({"x"}, introduce=True), "a", "y")
    )
    result = observe(new_memory(heap), Observation((reading,)))
    assert not result.published
    assert not heap.instances("x")
