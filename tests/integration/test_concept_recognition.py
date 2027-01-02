"""Concept recognition is shared by finalized and incremental input paths."""

import pytest


@pytest.mark.parametrize("route", ["normal", "incremental", "budgeted"])
def test_a_known_statement_outweighs_a_whole_new_concept_when_answering(route):
    from slang_core.inference import EvaluationBudget
    from slang_language import Engine, load_knowledge

    engine = Engine(load_knowledge("datasets/spatial-world"))

    def infer(text):
        if route == "incremental":
            stream = engine.begin()
            stream.feed(text)
            return stream.finish()
        if route == "budgeted":
            return engine.infer(text, budget=EvaluationBudget(max_steps=1000)).execution
        return engine.infer(text).execution

    infer("cup is red")
    result = infer("cup what-color?")
    assert result.answer == "red"
    strongest_red = max(c.weight for c in result.candidates if c.value == "red")
    strongest_unknown = max(c.weight for c in result.candidates if c.value is None)
    assert 0 < strongest_unknown < strongest_red
