from pathlib import Path

from evals.evaluation import evaluate
from slang import load_knowledge
from slang.inference import InferencePolicy

_MINIMAL = Path(__file__).resolve().parents[2] / "examples/minimal-world/knowledge.json"


def test_evaluation_separates_answer_accuracy_and_candidate_survival() -> None:
    knowledge = load_knowledge(_MINIMAL)
    report = evaluate(
        knowledge,
        ({
            "id": "known",
            "tags": ["location"],
            "turns": [
                {"text": "ball move to a", "output": None},
                {"text": "ball where?", "output": "a"},
            ],
        },),
        InferencePolicy(observation_only=True),
    )
    assert report["turns"] == 2
    assert report["silent_correct"] == 1
    assert report["answer_correct"] == 1
    assert report["cases_correct"] == 1
    assert report["first_prediction"] == {"selected": 1}
    assert report["gold_survival"] == {
        "2": {"total": 1, "retained": 1},
        "1": {"total": 1, "retained": 1},
        "0": {"total": 1, "retained": 1},
    }
    assert report["failures"] == []


def test_value_accuracy_is_distinct_from_exact_text() -> None:
    knowledge = load_knowledge(_MINIMAL)
    report = evaluate(
        knowledge,
        ({
            "id": "value",
            "turns": [
                {"text": "ball move to a", "output": None},
                {"text": "ball where?", "output": "ball at a", "answer_concept": "a"},
            ],
        },),
        InferencePolicy(observation_only=True),
    )
    assert report["answer_correct"] == 0
    assert report["value_correct"] == 1
    assert report["value_accuracy"] == 1.0
    assert report["first_prediction"] == {"selected": 1, "selected_but_wrong_output": 1}

