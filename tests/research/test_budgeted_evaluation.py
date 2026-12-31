from dataclasses import replace

import pytest
from slang_core.possibility import EvaluationBudget
from slang_core.semantic import Composition
from slang_language import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def test_relation_stage_never_evaluates_semantic_values(engine, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Meaning evaluation entered during relation exploration")

    monkeypatch.setattr(Composition, "modifications", forbidden)
    from slang_core.inference import _concept_lookup, _operations
    from slang_core.scoring import Comparison

    monkeypatch.setattr(Comparison, "connection", forbidden)
    monkeypatch.setattr(_concept_lookup, "remembered_fit", forbidden)
    monkeypatch.setattr(_operations, "evaluate", forbidden)
    task = engine.evaluate("red cup is light")
    result = task.run(EvaluationBudget(meaning_seconds=0))
    assert result.relation_complete
    assert not result.meaning_complete
    assert not result.readings
    assert result.execution is None
    assert not engine.memory.heap.facts()
    assert not engine.memory.branches
    task.close()


def test_zero_relation_budget_defers_all_work(engine):
    task = engine.evaluate("unseen move to kitchen")
    result = task.run(EvaluationBudget(relation_seconds=0))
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


def test_paused_and_unlimited_evaluation_agree(engine):
    task = engine.evaluate("red cup at kitchen")
    ticks = iter(range(100000))

    def clock():
        return next(ticks)

    results = []
    while not (
        result := task.run(EvaluationBudget(3, 3), clock=clock)
    ).meaning_complete:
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


def test_semantics_are_unchanged_by_relation_weights(engine):
    from slang_core.inference import interpret_all

    stream = engine.begin()
    stream.feed("cup is not red")
    reference = interpret_all(engine.compose("cup is not red"), engine.knowledge.space)
    actual = stream.interpretations

    def values(readings):
        return {(r.operations, r.expression, r.conflicts) for r in readings}

    assert values(actual) == values(reference)
    assert all(r.relation_evaluated for r in actual)


def test_meaning_stage_cannot_reweight_completed_relation(engine):
    from slang_core.inference import weigh_interpretations

    readings = engine.interpret("red cup is light")
    altered = tuple(replace(r, operand_log_weight=-7) for r in readings)
    assert all(
        r.operand_log_weight == -7
        for r in weigh_interpretations(altered, engine.knowledge.space)
    )


def test_cancelled_execution_does_not_publish_partial_memory(engine):
    task = engine.evaluate("red cup at kitchen")
    task.run(EvaluationBudget(meaning_seconds=0))
    ticks = iter(range(100000))

    def clock():
        return next(ticks)

    for _ in range(1000):
        result = task.run(EvaluationBudget(0, 3), clock=clock)
        if engine.memory.heap._temporary is not None:
            break
        assert not result.meaning_complete
    else:
        pytest.fail("Expected suspended memory execution")
    assert not engine.memory.heap.facts()
    assert not engine.memory.branches
    task.close()
    assert engine.memory.heap._temporary is None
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
    from slang_core.inference import RelationEvaluation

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
    from slang_core.inference.slots import Formation, Occurrence
    from slang_core.relational import Shape

    shape = Shape("atom")
    concept = engine.memory.heap.space.concepts["empty-test"]
    node = Formation(Occurrence(0, concept, shape), (), shape)
    ownership = []
    for patch, _ in engine.memory.parents():
        local = dict(patch)
        relation = RelationEvaluation(
            engine.memory.heap.space_for(local), heap=engine.memory.heap, local=local
        )
        ownership.append(relation.ownership(node))
    assert set(ownership) == {frozenset({"location"}), frozenset({"color_value"})}
