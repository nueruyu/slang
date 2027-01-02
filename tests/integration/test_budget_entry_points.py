from slang_core.inference import SearchBudget
from slang_language import Engine, load_knowledge


def test_text_and_incremental_entry_points_accept_the_same_budget():
    knowledge = load_knowledge("datasets/spatial-world")
    normal = Engine(knowledge)
    incremental = Engine(knowledge)
    for engine in (normal, incremental):
        engine.memory.publish([{("cup", "location"): "kitchen"}])
    budget = SearchBudget(max_steps=1000)
    answer = normal.interact("cup where?", budget=budget)
    stream = incremental.begin()
    stream.feed("cup where?")
    result = stream.finish(budget=budget)
    assert answer.output == "kitchen"
    assert result.answer == answer.execution.answer
