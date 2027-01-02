from dataclasses import replace

import pytest
from slang_core.inference import SearchBudget
from slang_core.models.possibility import EvaluatedInterpretation
from slang_core.models.semantic import Composition
from slang_language import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def test_relation_stage_never_evaluates_semantic_values(engine, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Meaning evaluation entered during relation exploration")

    monkeypatch.setattr(Composition, "modifications", forbidden)
    from slang_core.inference import _concept_lookup, _semantic_compiler
    from slang_core.models.semantic import Comparison

    monkeypatch.setattr(Comparison, "connection", forbidden)
    monkeypatch.setattr(_concept_lookup, "remembered_fit", forbidden)
    monkeypatch.setattr(_semantic_compiler, "evaluate", forbidden)
    task = engine.evaluate("red cup is light")
    result = task.run(SearchBudget(meaning_seconds=0))
    assert result.relation_complete
    assert not result.meaning_complete
    assert not result.readings
    assert result.execution is None
    assert not engine.memory.heap.facts()
    assert not engine.memory.branches
    task.close()


@pytest.mark.parametrize(
    "budget", [SearchBudget(relation_seconds=0), SearchBudget(total_seconds=0)]
)
def test_zero_budget_defers_all_work(engine, budget):
    task = engine.evaluate("unseen move to kitchen")
    result = task.run(budget)
    assert not result.relation_complete
    assert not result.meaning_complete
    assert not result.readings
    assert not engine.memory.heap.introduced
    task.close()


def signature(execution):
    return sorted(
        (
            (repr(r.operations), repr(r.expression), r.log_prior)
            for r in execution.readings
        )
    )


@pytest.mark.parametrize("budget", [SearchBudget(3, 3), SearchBudget(total_seconds=6)])
def test_paused_and_unlimited_evaluation_agree(engine, budget):
    task = engine.evaluate("red cup at kitchen")
    ticks = iter(range(100000))

    def clock():
        return next(ticks)

    results = []
    while not (result := task.run(budget, clock=clock)).meaning_complete:
        results.append(result)
        assert result.execution is None
        assert not engine.memory.branches
        assert not engine.memory.heap.facts()
    assert results
    expected_engine = Engine(load_knowledge("datasets/spatial-world"))
    expected = expected_engine.evaluate("red cup at kitchen").run()
    assert signature(result.execution) == signature(expected.execution)
    assert engine.memory.branches == expected_engine.memory.branches
    assert result.execution == task.run().execution


def test_total_budget_is_shared_by_preparation_and_meaning(engine):
    from slang_core import Inference
    from slang_core.inference import ObservationSource

    elapsed = 0
    work = []

    class Source(ObservationSource):
        def prepare(self):
            nonlocal elapsed
            for _ in range(3):
                elapsed += 1
                work.append("prepare")
                yield

        def interpretation_steps(self):
            nonlocal elapsed
            from slang_core.inference._progress import InferencePhase

            for _ in range(5):
                elapsed += 1
                work.append("meaning")
                yield InferencePhase.SEMANTIC

        def interpretations(self):
            return iter(())

    task = Inference(engine.memory, (Source(),))
    result = task.run(SearchBudget(total_seconds=5), clock=lambda: elapsed)
    assert result.relation_complete and not result.meaning_complete
    assert work == ["prepare"] * 3 + ["meaning"] * 2
    task.run(SearchBudget(total_seconds=2), clock=lambda: elapsed)
    assert work == ["prepare"] * 3 + ["meaning"] * 4
    assert task.run().meaning_complete
    assert work == ["prepare"] * 3 + ["meaning"] * 5
    task.close()


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf")])
def test_total_budget_rejects_invalid_duration(seconds):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        SearchBudget(total_seconds=seconds)


def test_semantics_are_unchanged_by_relation_weights(engine):
    from slang_core.inference import interpret_all

    stream = engine.begin()
    stream.feed("cup is not red")
    reference = interpret_all(engine.compose("cup is not red"), engine.knowledge.space)
    actual = stream.interpretations

    def values(readings):
        return {(r.operations, r.expression, r.conflicts) for r in readings}

    assert values(actual) == values(reference)
    assert all(isinstance(r, EvaluatedInterpretation) for r in actual)


def test_meaning_stage_cannot_reweight_completed_relation(engine):
    from slang_core.inference import weigh_interpretations

    readings = engine.interpret("red cup is light")
    altered = tuple(replace(r, recognition_log_weight=-7) for r in readings)
    assert all(
        r.recognition_log_weight == -7
        for r in weigh_interpretations(altered, engine.knowledge.space)
    )


def test_cancelled_execution_does_not_publish_partial_memory(engine):
    task = engine.evaluate("red cup at kitchen")
    task.run(SearchBudget(meaning_seconds=0))
    ticks = iter(range(100000))

    def clock():
        return next(ticks)

    for _ in range(1000):
        result = task.run(SearchBudget(3, 3), clock=clock)
        if engine.memory.heap.temporary_active:
            break
        assert not result.meaning_complete
    else:
        pytest.fail("Expected suspended memory execution")
    assert not engine.memory.heap.facts()
    assert not engine.memory.branches
    task.close()
    assert not engine.memory.heap.temporary_active
    assert not engine.memory.heap.facts()
    assert not engine.memory.branches
    assert engine.evaluate("cup at garden").run().execution.published


def test_multiple_observations_preserve_boundaries_and_learning(engine):
    result = engine.evaluate("unseen move to kitchen. unseen where?").run()
    assert result.meaning_complete
    assert result.execution.query
    assert result.execution.answer == "kitchen"
    expected = Engine(load_knowledge("datasets/spatial-world"))
    expected.infer("unseen move to kitchen")
    assert expected.infer("unseen where?").execution.answer == result.execution.answer
    assert engine.memory.branches == expected.memory.branches


def test_ownership_alternatives_do_not_mix_worlds(engine):
    from slang_core.inference import RelationEvaluator

    engine.memory.publish(
        [
            {("cup", "location"): "kitchen"},
            {("cup", "color_value"): "red"},
        ]
    )
    # Use an introduced empty concept to distinguish inherited ownership.
    engine.memory.heap.introduce(("empty-test",))
    engine.memory.publish(
        [
            {("empty-test", "location"): "kitchen"},
            {("empty-test", "color_value"): "red"},
        ]
    )
    from slang_core.models.relational import Shape
    from slang_core.models.relational._formation import Formation, Occurrence

    shape = Shape("atom")
    concept = engine.memory.heap.space.concepts["empty-test"]
    node = Formation(Occurrence(0, concept, shape), (), shape)
    ownership = []
    for patch, _ in engine.memory.parents():
        local = dict(patch)
        relation = RelationEvaluator(
            engine.memory.heap.space_for(local), heap=engine.memory.heap, local=local
        )
        ownership.append(relation.ownership(node))
    assert set(ownership) == {frozenset({"location"}), frozenset({"color_value"})}


def test_partial_world_is_evaluated_before_all_readings_and_survives_close(engine):
    task = engine.evaluate("red cup at kitchen")
    task.run(SearchBudget(meaning_seconds=0))
    ticks = iter(range(100000))
    for _ in range(1000):
        result = task.run(SearchBudget(3, 3), clock=lambda: next(ticks))
        world = next(
            (
                world
                for world in result.worlds
                if any(isinstance(subject, int) for (subject, _), _ in world.facts)
            ),
            None,
        )
        if world is not None:
            break
    else:
        pytest.fail("No completed world returned")
    assert not result.meaning_complete
    assert result.execution is None
    assert any(
        not entry.complete for stage in task._stages for entry in stage.entries.values()
    )
    assert result.worlds
    assert not engine.memory.heap.facts()
    dynamic = [subject for (subject, _), _ in world.facts if isinstance(subject, int)]
    assert dynamic
    values = [result.heap.meaning(subject) for subject in dynamic]
    task.close()
    assert [result.heap.meaning(subject) for subject in dynamic] == values
    assert not engine.memory.heap.facts()


def test_output_limit_does_not_change_retained_worlds_or_weights(engine):
    task = engine.evaluate("cup at kitchen")
    result = task.run(limit=1)
    full = task.run()
    assert result.meaning_complete
    assert len(result.worlds) == 1
    assert len(full.worlds) > 1
    assert result.worlds == full.worlds[:1]
    assert result.execution == full.execution
    assert all(
        a.log_weight >= b.log_weight for a, b in zip(full.worlds, full.worlds[1:])
    )
    assert task.run(limit=0).worlds == ()


def test_owned_fields_do_not_resolve_values_in_relation_stage(engine, monkeypatch):
    engine.infer("unseen at kitchen")

    def forbidden(*args, **kwargs):
        raise AssertionError("Semantic field calculation during relation stage")

    monkeypatch.setattr(engine.memory.heap, "field", forbidden)
    monkeypatch.setattr(engine.memory, "parents", forbidden)
    task = engine.evaluate("unseen is red")
    result = task.run(SearchBudget(meaning_seconds=0))
    assert result.relation_complete
    assert not result.readings
    task.close()


def test_query_returns_evaluated_answers_before_finishing(engine):
    engine.memory.publish(
        [
            {("cup", "location"): "kitchen"},
            {("cup", "location"): "garden"},
        ]
    )
    task = engine.evaluate("cup where?")
    task.run(SearchBudget(meaning_seconds=0))
    ticks = iter(range(100000))
    partial = None
    for _ in range(1000):
        result = task.run(SearchBudget(3, 3), clock=lambda: next(ticks))
        if result.answers and not result.meaning_complete:
            partial = result
            break
        if result.meaning_complete:
            break
    assert partial is not None
    assert partial.execution is None
    assert partial.heap is not None
    assert not partial.weights_complete
    completed = task.run()
    assert completed.execution.query
    assert completed.weights_complete
    assert len(completed.answers) >= len(partial.answers)
    assert all(
        any(
            (a.value, a.attribute) == (answer.value, answer.attribute)
            for a in completed.answers
        )
        for answer in partial.answers
    )
