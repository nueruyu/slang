import pytest
from slang_core.common import Work
from slang_core.inference import EvaluationBudget
from slang_language import Engine, load_knowledge


def test_work_stops_at_the_requested_advance_and_resumes():
    visited = []

    def advances():
        for value in range(3):
            visited.append(value)
            yield
        return "complete"

    work = Work(advances())
    assert not work.run(max_steps=0)
    assert visited == []
    assert not work.run(max_steps=2)
    assert visited == [0, 1]
    assert work.steps == 2
    assert work.run(max_steps=2)
    assert visited == [0, 1, 2]
    assert work.steps == 4
    assert work.result == "complete"
    assert work.run(max_steps=1)
    assert work.steps == 4


@pytest.mark.parametrize("count", [-1, True, 1.5, float("inf")])
def test_step_budget_requires_a_nonnegative_integer(count):
    with pytest.raises(ValueError, match="nonnegative integer"):
        EvaluationBudget(max_steps=count)
    with pytest.raises(ValueError, match="nonnegative integer"):
        Work(iter(())).run(max_steps=count)


def test_zero_steps_do_not_observe_input():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    task = engine.evaluate("unseen move to kitchen")
    try:
        result = task.run(EvaluationBudget(max_steps=0))
        assert result.steps == 0
        assert not result.relation_complete
        assert not result.meaning_complete
        assert not engine.memory.heap.introduced
    finally:
        task.close()


@pytest.mark.parametrize("text", ["cup", "cup at kitchen", "cup where?"])
def test_steps_are_shared_across_stages_and_resumption_preserves_results(text):
    knowledge = load_knowledge("datasets/spatial-world")
    engine = Engine(knowledge)
    task = engine.evaluate(text)
    expected_task = Engine(knowledge).evaluate(text)

    def no_clock():
        pytest.fail("A step-only budget should not need a clock")

    try:
        previous = 0
        saw_preparation = not task.run(EvaluationBudget(max_steps=0)).relation_complete
        saw_meaning = False
        for _ in range(1000):
            result = task.run(EvaluationBudget(max_steps=3), clock=no_clock)
            assert 0 <= result.steps - previous <= 3
            previous = result.steps
            saw_preparation |= not result.relation_complete
            saw_meaning |= result.relation_complete and not result.meaning_complete
            if result.meaning_complete:
                break
            assert result.execution is None
        else:
            pytest.fail("The small exhaustive example did not complete")
        expected = expected_task.run()
        assert saw_preparation and saw_meaning
        assert result.steps == expected.steps
        assert result.execution == expected.execution
        assert result.worlds == expected.worlds
        assert result.answers == expected.answers
        assert task.run(EvaluationBudget(max_steps=3)).steps == result.steps
    finally:
        task.close()
        expected_task.close()


def test_time_budget_can_stop_before_the_step_limit():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    task = engine.evaluate("cup")
    try:
        result = task.run(EvaluationBudget(total_seconds=0, max_steps=100))
        assert result.steps == 0
        assert not result.meaning_complete
    finally:
        task.close()
