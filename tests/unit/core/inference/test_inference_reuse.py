from slang_core import Inference
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import ReadingSource, RelationEvaluator, _updates
from slang_core.models.memory import Memory
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation, Formation, Occurrence, Shape
from slang_core.models.semantic import Concept


def test_owned_fields_reuse_the_view_until_definitions_change(monkeypatch):
    heap = ConceptHeap(
        {
            c.id: c
            for c in (Concept("axis"), Concept("item", attributes={"axis": set()}))
        }
    )
    evaluator = RelationEvaluator(heap.space, heap=heap, local={})
    shape = Shape("atom")
    node = Formation(Occurrence(0, heap.space.concepts["item"], shape), (), shape)
    calls = []
    original = heap.space_for

    def counted(local=None):
        calls.append(local)
        return original(local)

    monkeypatch.setattr(heap, "space_for", counted)
    for _ in range(10):
        assert evaluator.ownership(node) == {"axis"}
    assert len(calls) <= 1
    heap.introduce(["unknown"])
    fresh = Formation(Occurrence(1, heap.space.concepts["unknown"], shape), (), shape)
    previous = len(calls)
    assert evaluator.ownership(fresh) == frozenset()
    for _ in range(10):
        assert evaluator.ownership(node) == {"axis"}
    assert len(calls) == previous + 1


def test_input_evidence_evaluator_is_retained_across_interpretations(monkeypatch):
    state = Memory(
        ConceptHeap(
            {name: Concept(name) for name in ("cup", "place", "garden", "kitchen")}
        )
    )
    readings = tuple(
        Interpretation.of(BoundOperation("input", "cup", "place", value))
        for value in ("garden", "kitchen")
    )
    created = []
    original = _updates._InputEvaluation

    class Counted(original):
        def __init__(self, heap):
            created.append(heap)
            super().__init__(heap)

    monkeypatch.setattr(_updates, "_InputEvaluation", Counted)
    Inference(state, (ReadingSource(state, readings),)).finish()
    assert len(created) == 1
    assert {state.heap.read("cup", "place", local) for local, _ in state.worlds()} == {
        "garden",
        "kitchen",
    }


def test_parent_queries_refresh_only_when_definitions_change():
    from slang_core.inference._concept_lookup import ConceptLookup
    from slang_core.inference._parents import ParentSearch
    from slang_core.models.possibility._interpretation import EvaluatedInterpretation

    state = Memory(
        ConceptHeap({name: Concept(name) for name in ("cup", "place", "garden")})
    )
    created = []

    class TrackedParents(ParentSearch):
        def __init__(self, space, excluded):
            super().__init__(space, excluded)
            created.append(self)

    updates = _updates.WorldUpdates(
        state,
        1,
        choices=ConceptLookup(state),
        parent_search=TrackedParents,
    )
    reading = EvaluatedInterpretation.prepare(
        Interpretation.of(BoundOperation("input", "cup", "place", "garden"))
    )
    for _ in range(2):
        list(updates.apply(reading))
    assert len(created) == 1
    state.heap.introduce(["unknown"])
    list(updates.apply(reading))
    assert len(created) == 2
    assert created[-1].space is state.heap.space
    assert created[-1].excluded == {"unknown"}
