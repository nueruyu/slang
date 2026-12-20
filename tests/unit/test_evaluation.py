from pathlib import Path

from evals.evaluation import evaluate
from slang_language import load_knowledge

_MINIMAL = Path(__file__).resolve().parents[2] / "examples/minimal-world/knowledge.json"


def test_evaluation_counts_committed_attributes_and_answers() -> None:
    knowledge = load_knowledge(_MINIMAL)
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


def test_value_accuracy_is_distinct_from_exact_text() -> None:
    knowledge = load_knowledge(_MINIMAL)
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
