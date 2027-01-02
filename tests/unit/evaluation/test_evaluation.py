from evals.evaluation import evaluate
from slang_language import load_knowledge


def test_evaluation_counts_committed_attributes_and_answers(
    minimal_world_directory, monkeypatch
) -> None:
    from slang_core.inference import Execution
    from slang_language import TurnResult

    class RecordedEngine:
        def __init__(self, knowledge):
            self.turns = iter(
                (
                    TurnResult(
                        None,
                        (),
                        "end",
                        execution=Execution(
                            (), committed=frozenset({(("ball", "location"), "a")})
                        ),
                    ),
                    TurnResult(
                        "a",
                        ("a",),
                        "end",
                        execution=Execution((), query=True, answer="a"),
                    ),
                )
            )

        def interact(self, text, *, budget):
            return next(self.turns)

    # Test report accounting independently of whether an ambiguous sentence
    # commits a fact shared by every retained interpretation.
    monkeypatch.setattr("evals.evaluation.Engine", RecordedEngine)
    knowledge = load_knowledge((minimal_world_directory / "knowledge.json"))
    report = evaluate(
        knowledge,
        (
            {
                "id": "known",
                "tags": ["location"],
                "turns": [
                    {"text": "ball move to a", "output": None},
                    {"text": "ball where?", "output": "a"},
                ],
            },
        ),
    )
    assert report["turns"] == 2
    assert report["silent_correct"] == 1
    assert report["answer_correct"] == 1
    assert report["cases_correct"] == 1
    assert report["committed_attributes"] == 1
    assert report["failures"] == []


def test_value_accuracy_is_distinct_from_exact_text(minimal_world_directory) -> None:
    knowledge = load_knowledge((minimal_world_directory / "knowledge.json"))
    report = evaluate(
        knowledge,
        (
            {
                "id": "value",
                "turns": [
                    {"text": "ball move to a", "output": None},
                    {
                        "text": "ball where?",
                        "output": "ball at a",
                        "answer_concept": "a",
                    },
                ],
            },
        ),
    )
    assert report["answer_correct"] == 0
    assert report["value_correct"] == 1
    assert report["value_accuracy"] == 1.0
    assert report["failures"][0]["value_correct"] is True
