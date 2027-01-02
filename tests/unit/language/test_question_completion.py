from types import SimpleNamespace

import pytest
from slang_core.inference import Execution
from slang_language import Engine, load_knowledge


@pytest.mark.parametrize("text", ["is cup red?", "cup is red?!", "cup？"])
def test_unanswered_marked_question_is_not_a_silent_expression(monkeypatch, text):
    from dataclasses import replace

    knowledge = replace(load_knowledge("datasets/spatial-world"), question_marks="?？")
    engine = Engine(knowledge)
    # A completed expression has no answer. Search completion is independent
    # of the language adapter's obligation to represent an unanswered question.
    monkeypatch.setattr(
        engine,
        "evaluate",
        lambda *a, **kw: SimpleNamespace(
            finish=lambda budget: Execution((), exhaustive=False),
        ),
    )
    result = engine.interact(text)
    assert result.termination == "abstained"
    assert result.output == "unknown"
    assert not result.execution.published
