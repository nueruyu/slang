from slang_core.inference import Effect, Interpretation, Observation, observe
from slang_core.memory import ConceptHeap, new_memory
from slang_core.semantic import Composition, Concept


def test_different_occurrences_with_the_same_description_and_a_shared_operand():
    concepts = {k: Concept(k) for k in ("item", "link", "color", "red")}
    concepts["item"] = Concept("item", attributes={"link": set(), "color": set()})
    state = new_memory(ConceptHeap(concepts))
    a, b = (
        Composition(
            {"item"}, key=(0, n), sources=frozenset({"labels", "composition", "memory"})
        )
        for n in (0, 1)
    )
    pair = Interpretation.of(
        Effect("assign", a, "link", b), Effect("include", b, "color", "red")
    )
    assert observe(state, Observation((pair,))).published
    left, right = state.heap.instances("item")
    assert left != right
    options = state.snapshots(
        {(s, k) for s in ("item", left, right) for k in ("link", "color")}
    )
    assert len(options) == 4
    for patch in options:
        row = dict(patch)
        links = [v for (_, k), v in row.items() if k == "link" and v is not None]
        assert len(links) == 1
        assert row[links[0], "color"] == "red"
    check = Interpretation.of(Effect("read", Composition({"item"}, key=2), "link"))
    result = observe(state, Observation((check,)))
    assert result.answer is None
    assert {c.value for c in result.candidates} == {right, "item", None}


def test_failed_writes_release_fresh_candidates():
    heap = ConceptHeap({k: Concept(k) for k in ("x", "y", "a")})
    reading = Interpretation.of(
        Effect(
            "assign",
            Composition(
                {"x"}, key=1, sources=frozenset({"labels", "composition", "memory"})
            ),
            "a",
            "y",
        )
    )
    result = observe(new_memory(heap), Observation((reading,)))
    assert not result.published
    assert not heap.instances("x")


def test_confidence_keeps_both_signs_without_counting_repetition():
    from slang_core.memory import Confidence, SupportLevels

    concepts = {k: Concept(k) for k in ("x", "a", "v")}
    heap = ConceptHeap(concepts)
    state = new_memory(heap)

    def send(kind, confidence):
        reading = Interpretation.of(Effect(kind, "x", "a", "v"))
        observe(state, Observation((reading,), confidence))

    send("include", 0.8)
    for _ in range(4):
        send("remove", 0.2)
    assert heap.read("x", "a") == "v"
    assert heap.local("x", Confidence("a", "v")) == SupportLevels(0.8, 0.2)
    send("remove", 0.9)
    assert not heap.read("x", "a")
    assert heap.local("x", Confidence("a", "v")) == SupportLevels(0.8, 0.9)


def test_static_fact_has_full_confidence():
    concepts = {k: Concept(k) for k in ("a", "v")}
    concepts["x"] = Concept("x", attributes={"a": {"v"}})
    heap = ConceptHeap(concepts)
    observe(
        new_memory(heap),
        Observation((Interpretation.of(Effect("remove", "x", "a", "v")),), 0.9),
    )
    assert heap.read("x", "a") == "v"


def test_replacement_retains_competing_strengths_and_never_adds_repetitions():
    from slang_core.memory import Confidence

    concepts = {
        name: Concept(name, attributes={"axis": set()})
        for name in ("first", "second", "subject")
    }
    concepts["axis"] = Concept("axis")
    state = new_memory(ConceptHeap(concepts))

    def send(value, strength):
        effect = Effect("assign", "subject", "axis", value)
        observe(state, Observation((Interpretation.of(effect),), strength))

    send("first", 0.8)
    for _ in range(3):
        send("second", 0.4)
    assert state.heap.read("subject", "axis") == "first"
    key = Confidence("axis")
    assert dict(state.heap.local("subject", key).alternatives) == {
        "first": 0.8,
        "second": 0.4,
    }
    send("second", 0.9)
    assert state.heap.read("subject", "axis") == "second"
    assert dict(state.heap.local("subject", key).alternatives) == {
        "first": 0.8,
        "second": 0.9,
    }


def test_full_strength_replacement_keeps_the_displaced_alternative():
    from slang_core.memory import Confidence

    heap = ConceptHeap(
        {k: Concept(k, attributes={"axis": set()}) for k in ("x", "a", "b", "axis")}
    )
    state = new_memory(heap)
    for value in ("a", "b"):
        reading = Interpretation.of(Effect("assign", "x", "axis", value))
        observe(state, Observation((reading,), 1.0))
    assert heap.read("x", "axis") == "b"
    assert dict(heap.local("x", Confidence("axis")).alternatives) == {"a": 1, "b": 1}
