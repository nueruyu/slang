import pytest
from slang_core.inference import SearchBudget
from slang_core.models.possibility import Support
from slang_language import Engine, load_knowledge


def test_equal_facts_share_input_work_without_sharing_world_priority():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.memory.publish_branches(
        [
            (frozenset(), Support(log_weight=-10)),
            (frozenset(), Support(log_weight=0)),
        ]
    )
    task = engine.evaluate("cup")
    try:
        task.run(SearchBudget(max_steps=100), limit=0)
        stage = task._stages[0]
        first, second = stage.parents
        assert len(stage.entries) == 1
        assert first.entry.log_weight is not None
        assert second.log_weight - first.log_weight == pytest.approx(10)
    finally:
        task.close()
