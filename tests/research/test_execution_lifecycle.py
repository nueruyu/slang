"""All input modes use the same evaluation and publication semantics."""

from dataclasses import replace

import pytest
from slang_core import Inference, observe
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import (
    Observation,
    ObservationSource,
    ReadingSource,
    SearchBudget,
)
from slang_core.models.memory import Memory
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Concept
from slang_language import Engine, load_knowledge


@pytest.mark.parametrize(
    "text",
    [
        "red cup at kitchen",
        "unseen move to kitchen. unseen where?",
        "cup is not red",
    ],
)
def test_normal_incremental_and_budgeted_execution_agree(text):
    knowledge = load_knowledge("datasets/spatial-world")
    normal = Engine(knowledge)
    expected = normal.evaluate(text).run().execution
    incremental = Engine(knowledge)
    stream = incremental.begin()
    for word in text.replace(".", " . ").replace("?", " ? ").split():
        stream.add(word)
    actual = stream.evaluate().run().execution
    budgeted = Engine(knowledge)
    task = budgeted.evaluate(text)
    ticks = iter(range(1000000))
    while not (
        result := task.run(SearchBudget(5, 5), limit=0, clock=lambda: next(ticks))
    ).meaning_complete:
        assert result.execution is None
    assert_equivalent(actual, expected)
    assert_equivalent(result.execution, expected)
    assert (
        incremental.memory.branches
        == normal.memory.branches
        == budgeted.memory.branches
    )
    assert (
        incremental.memory.heap.facts()
        == normal.memory.heap.facts()
        == budgeted.memory.heap.facts()
    )
    task.close()


def assert_equivalent(actual, expected):
    assert replace(actual, readings=(), candidates=()) == replace(
        expected, readings=(), candidates=()
    )
    assert sorted(map(repr, actual.readings)) == sorted(map(repr, expected.readings))

    def candidates(execution):
        return sorted(
            (repr(c.value), repr(c.attribute), c.log_weight)
            for c in execution.candidates
        )

    a, b = candidates(actual), candidates(expected)
    assert len(a) == len(b)
    for left, right in zip(a, b, strict=True):
        assert left[:2] == right[:2]
        assert left[2] == pytest.approx(right[2], rel=0, abs=1e-12)


def test_direct_core_execution_uses_the_resumable_lifecycle():
    vocabulary = {name: Concept(name) for name in ("item", "location", "room")}
    observation = Observation(
        (Interpretation.of(BoundOperation("input", "item", "location", "room")),)
    )
    normal = Memory(ConceptHeap(vocabulary))
    expected = observe(normal, observation)
    paused = Memory(ConceptHeap(vocabulary))
    task = Inference(paused, (ReadingSource(paused, observation.interpretations),))
    result = task.run(SearchBudget(meaning_seconds=0))
    assert result.relation_complete and not result.meaning_complete
    assert not paused.heap.facts()
    assert task.run().execution == expected
    assert paused.heap.facts() == normal.heap.facts()


def test_meaning_execution_rejects_unprepared_source_output():
    class BrokenSource(ObservationSource):
        def prepare(self):
            yield

        def interpretations(self):
            yield Interpretation.of()

    memory = Memory(ConceptHeap({"item": Concept("item")}))
    task = Inference(memory, (BrokenSource(),))
    with pytest.raises(ValueError, match="completed relation factors"):
        task.run()
    task.close()
    assert not memory.heap.temporary_active
    assert not memory.heap.facts()
