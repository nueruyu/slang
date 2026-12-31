"""All input modes use the same evaluation and publication semantics."""

import pytest
from slang_core.inference import (
    BoundOperation,
    Evaluation,
    EvaluationBudget,
    Interpretation,
    Observation,
    ObservationSource,
    ReadingSource,
    observe,
)
from slang_core.memory import ConceptHeap, Memory
from slang_core.semantic import Concept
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
    expected = normal.infer(text).execution
    incremental = Engine(knowledge)
    stream = incremental.begin()
    for word in text.replace(".", " . ").replace("?", " ? ").split():
        stream.add(word)
    actual = stream.finish()
    budgeted = Engine(knowledge)
    task = budgeted.evaluate(text)
    ticks = iter(range(1000000))
    while not (
        result := task.run(EvaluationBudget(5, 5), limit=0, clock=lambda: next(ticks))
    ).meaning_complete:
        assert result.execution is None
    assert actual == expected == result.execution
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


def test_direct_core_execution_uses_the_resumable_lifecycle():
    vocabulary = {name: Concept(name) for name in ("item", "location", "room")}
    observation = Observation(
        (Interpretation.of(BoundOperation("input", "item", "location", "room")),)
    )
    normal = Memory(ConceptHeap(vocabulary))
    expected = observe(normal, observation)
    paused = Memory(ConceptHeap(vocabulary))
    task = Evaluation(paused, (ReadingSource(paused, observation.interpretations),))
    result = task.run(EvaluationBudget(meaning_seconds=0))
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
    task = Evaluation(memory, (BrokenSource(),))
    with pytest.raises(ValueError, match="completed relation factors"):
        task.run()
    task.close()
    assert not memory.heap.temporary_active
    assert not memory.heap.facts()
