"""Observation and parent invariants do not require language search."""

import pytest
from slang_core import Inference
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import ReadingSource
from slang_core.models.memory import Memory, Parents
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Concept


def learning_memory():
    concepts = [
        Concept(k) for k in ("position", "color", "weight", "brightness", "value")
    ]
    concepts += [
        Concept("spatial", attributes={"position": set()}),
        Concept("object", {"spatial"}, attributes={"color": set()}),
        Concept("weighable", {"object"}, attributes={"weight": set()}),
        Concept("luminous", {"object"}, attributes={"brightness": set()}),
        Concept("weighable_place", {"spatial"}, attributes={"weight": set()}),
        Concept("colored_weight", attributes={"color": set(), "weight": set()}),
        Concept("specialized", {"weighable"}, attributes={"weight": {"value"}}),
    ]
    heap = ConceptHeap({c.id: c for c in concepts})
    heap.introduce(["x"])
    return Memory(heap)


def write(state, *axes, exhaustive):
    readings = tuple(
        Interpretation.of(BoundOperation("input", "x", axis, "value")) for axis in axes
    )
    return exhaustive(Inference(state, (ReadingSource(state, readings),)))


@pytest.mark.parametrize(
    "axes", [("position", "color", "weight"), ("weight", "position", "color")]
)
def test_parent_and_individual_alternatives_preserve_all_observations(axes, exhaustive):
    state = learning_memory()
    heap = state.heap
    for axis in axes:
        assert write(state, axis, exhaustive=exhaustive).published
    parents, assignments = set(), set()
    for patch, support in state.parents():
        local = dict(patch)
        parents.update(local["x", Parents()])
        subjects = {"x", *heap.instances("x")}
        assert {axis for s in subjects for axis in heap.observations(s, local)} == set(
            axes
        )
        owners = [
            next(s for s in subjects if axis in heap.observations(s, local))
            for axis in axes
        ]
        unique = list(dict.fromkeys(owners))
        assignments.add(tuple(unique.index(s) for s in owners))
        assert len(support.evidence) == 3
    assert parents == {
        "spatial",
        "object",
        "weighable",
        "weighable_place",
        "colored_weight",
    }
    assert any(not dict(p)["x", Parents()] for p, _ in state.parents())
    assert assignments == {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)}
    assert not heap.space.concepts["x"].attributes
    assert not heap.space.concepts["x"].labels
    before = state.branches
    for axis in axes:
        readings = (Interpretation.of(BoundOperation("read", "x", axis)),)
        result = exhaustive(Inference(state, (ReadingSource(state, readings),)))
        assert {c.value for c in result.candidates} == {"value", None}
    assert state.branches is before


def test_alternative_attributes_never_cross_worlds(exhaustive):
    state = learning_memory()
    write(state, "position", exhaustive=exhaustive)
    write(state, "color", exhaustive=exhaustive)
    write(state, "weight", "brightness", exhaustive=exhaustive)
    observed = set()
    for patch, support in state.parents():
        local = dict(patch)
        axes = frozenset(
            a
            for s in {"x", *state.heap.instances("x")}
            for a in state.heap.observations(s, local)
        )
        for parent in local["x", Parents()]:
            assert (
                axes
                & state.heap.space.concepts[parent]
                .resolved_attributes(state.heap.space.concepts)
                .keys()
            )
        observed.add(axes)
        assert len(support.evidence) == 3
    assert observed == {
        frozenset({"position", "color", "weight"}),
        frozenset({"position", "color", "brightness"}),
    }


def test_another_value_preserves_parent_candidates_and_observed_axes(exhaustive):
    concepts = [Concept(name) for name in ("position", "color", "value", "other_value")]
    concepts += [
        Concept("spatial", attributes={"position": set()}),
        Concept("object", {"spatial"}, attributes={"color": set()}),
    ]
    heap = ConceptHeap({c.id: c for c in concepts})
    heap.introduce(["x"])
    state = Memory(heap)
    write(state, "position", exhaustive=exhaustive)
    write(state, "color", exhaustive=exhaustive)

    def parents():
        return {frozenset(dict(p)["x", Parents()]) for p, _ in state.parents()}

    expected = parents()
    assert expected == {frozenset({"spatial"}), frozenset({"object"}), frozenset()}
    reading = Interpretation.of(BoundOperation("input", "x", "color", "other_value"))
    exhaustive(Inference(state, (ReadingSource(state, (reading,)),)))
    assert parents() == expected
    for patch, _ in state.parents():
        assert {
            axis
            for subject in {"x", *state.heap.instances("x")}
            for axis in state.heap.observations(subject, dict(patch))
        } == {"position", "color"}
