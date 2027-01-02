from math import exp

import pytest
from slang_core.inference import (
    BoundOperation,
    Evaluation,
    EvaluationBudget,
    EvaluationPhase,
    Interpretation,
    ObservationSource,
    PreparedInterpretation,
    execute,
)
from slang_core.memory import ConceptHeap, Memory
from slang_core.semantic import Concept
from slang_language import Engine, load_knowledge


class PendingSource(ObservationSource):
    def __init__(self, *readings):
        self.readings = readings
        self.tail_reached = False

    def prepare(self):
        yield

    def interpretation_steps(self):
        for reading in self.readings:
            yield PreparedInterpretation.prepare(reading)
        for _ in range(10000):
            yield EvaluationPhase.SEMANTIC
        self.tail_reached = True

    def interpretations(self):
        return (
            row
            for row in self.interpretation_steps()
            if isinstance(row, PreparedInterpretation)
        )


@pytest.fixture
def memory():
    return Memory(
        ConceptHeap(
            {name: Concept(name) for name in ("cup", "dog", "location", "a", "b")}
        )
    )


def test_budget_returns_the_evaluated_answer_as_a_normal_result(memory):
    memory.publish([{("cup", "location"): "a"}])
    before = memory.heap.facts()
    source = PendingSource(Interpretation.of(BoundOperation("read", "cup", "location")))
    task = Evaluation(memory, (source,))
    result = task.finish(EvaluationBudget(max_steps=100))
    assert result.query and result.answer == "a"
    assert result.candidates
    assert not result.exhaustive
    assert task.steps == 100
    assert not source.tail_reached
    assert memory.heap.facts() == before
    assert not memory.heap.temporary_active


def test_budget_keeps_evaluated_worlds_separate_and_reusable(memory):
    source = PendingSource(
        Interpretation.of(
            BoundOperation("input", "cup", "location", "a"),
            BoundOperation("input", "dog", "location", "b"),
        ),
        Interpretation.of(
            BoundOperation("input", "cup", "location", "b"),
            BoundOperation("input", "dog", "location", "a"),
        ),
    )
    task = Evaluation(memory, (source,))
    result = task.finish(EvaluationBudget(max_steps=300))
    assert result.published and not result.exhaustive
    assert not source.tail_reached
    worlds = list(memory.parents())
    pairs = {
        (dict(patch)["cup", "location"], dict(patch)["dog", "location"])
        for patch, _ in worlds
    }
    assert pairs == {("a", "b"), ("b", "a")}
    assert [exp(support.log_weight) for _, support in worlds] == pytest.approx(
        [0.5, 0.5]
    )
    answer = execute(
        memory,
        (Interpretation.of(BoundOperation("read", "cup", "location")),),
        budget=EvaluationBudget(max_steps=300),
    )
    assert {candidate.value for candidate in answer.candidates} >= {"a", "b"}
    assert not memory.heap.temporary_active


def test_zero_budget_returns_no_candidate_without_changing_memory(memory):
    memory.publish([{("cup", "location"): "a"}])
    before = memory.heap.facts()
    source = PendingSource(
        Interpretation.of(BoundOperation("input", "cup", "location", "b"))
    )
    result = Evaluation(memory, (source,)).finish(EvaluationBudget(max_steps=0))
    assert not result.exhaustive
    assert not result.candidates and not result.published
    assert memory.heap.facts() == before


def test_text_and_incremental_entry_points_accept_the_same_budget():
    knowledge = load_knowledge("datasets/spatial-world")
    normal = Engine(knowledge)
    incremental = Engine(knowledge)
    for engine in (normal, incremental):
        engine.memory.publish([{("cup", "location"): "kitchen"}])
    budget = EvaluationBudget(max_steps=1000)
    answer = normal.interact("cup where?", budget=budget)
    stream = incremental.begin()
    stream.feed("cup where?")
    result = stream.finish(budget=budget)
    assert answer.output == "kitchen"
    assert result.answer == answer.execution.answer
