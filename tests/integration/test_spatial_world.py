import json
from pathlib import Path

import pytest

from slang import Engine, load_knowledge
from slang.inference import InferencePolicy

_ROOT = Path(__file__).resolve().parents[2]
_MINIMAL = _ROOT / "examples/minimal-world"
_CASES = json.loads((_MINIMAL / "cases/challenge/location.json").read_text())


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_abstract_patterns_without_concrete_answers(case: dict) -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    for turn in case["turns"]:
        result = engine.interact(turn["text"])
        assert result.output == turn["output"], (
            turn["text"],
            result.termination,
            [
                [
                    (candidate.concept_id, candidate.score, candidate.pattern_score, candidate.context_support)
                    for candidate in prediction.candidates[:3]
                ]
                for prediction in result.predictions
            ],
        )
        assert result.predictions


def test_unrecognized_input_keeps_its_position() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("unrecognized ball")

    assert result.output == "unknown"
    assert result.termination == "unknown_input"
    assert result.unrecognized_words == ("unrecognized",)
    assert () in engine.memory.context(32)


def test_structured_dataset_uses_temporal_patterns() -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    engine = Engine(knowledge, policy=InferencePolicy(retrieval_limit=32))
    result = engine.interact("notebook at office")

    assert result.predictions
    assert result.predictions[0].levels
    assert result.termination in {"end", "abstained", "limit"}
    assert knowledge.temporal_patterns
    assert not hasattr(knowledge, "background")


def test_color_question_distinguishes_gold_from_the_material() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("coin is gold")
    assert engine.interact("coin what-color?").concepts == ("gold_color",)


@pytest.mark.parametrize("target_first", [True, False])
def test_shared_copula_does_not_outweigh_the_queried_noun(target_first: bool) -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    observations = ["key at office", "drum is at library"]
    for text in observations if target_first else reversed(observations):
        assert engine.interact(text).output is None
    result = engine.interact("where is key?")
    assert result.concepts == ("office",)
    assert result.termination == "end"


@pytest.mark.parametrize("typical_first", [True, False])
@pytest.mark.parametrize(("question", "answer"), [("fish home?", "pond"), ("fish where?", "river")])
def test_relation_evidence_survives_both_observation_orders(
    typical_first: bool, question: str, answer: str,
) -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    observations = ["fish belongs in pond", "fish at river"]
    for text in observations if typical_first else reversed(observations):
        assert engine.interact(text).output is None
    result = engine.interact(question)
    assert result.concepts == (answer,)
    assert result.termination == "end"


@pytest.mark.parametrize(("event", "answer"), [
    ("ball move to b from a", "b"),
    ("ball move from a", "unknown"),
])
def test_location_is_constrained_by_the_observed_relation(event: str, answer: str) -> None:
    engine = Engine(load_knowledge(_MINIMAL / "knowledge.json"))
    assert engine.interact(event).output is None
    assert engine.interact("ball where?").output == answer


def test_reordering_constituents_does_not_change_destination_support() -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")

    def support(event: str) -> float:
        engine = Engine(knowledge)
        engine.interact(event)
        answer = engine.interact("ball where?")
        assert answer.output == "b"
        return answer.predictions[0].candidates[0].context_support

    assert support("ball move from a to b") == support("ball move to b from a")


def test_rejected_input_is_visible_in_history_but_cannot_ground_an_answer() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("bedroom move to pond")
    assert result.output == "unknown"
    assert result.input_issue and result.input_issue.reason == "incompatible"
    assert engine.memory.context(32)[1][0].concept_id == "bedroom"
    assert engine.memory.inference_context(32)[1] == ()
    assert engine.interact("bedroom where?").output == "unknown"


def test_context_can_break_a_tie_between_supported_senses() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("crane belongs in harbor")
    assert result.output == "unknown"
    assert result.input_issue and result.input_issue.reason == "ambiguous"
    assert set(result.input_issue.alternatives) == {"crane_bird", "crane_machine"}
    assert engine.interact("crane belongs in wetland").output is None


@pytest.mark.parametrize(("phrase", "expected"), [
    ("ball move to the guitar", "unknown"),
    ("ball move to the kitchen", None),
    ("coin at the bank", "unknown"),
])
def test_input_evidence_skips_incomparable_modifiers(phrase: str, expected: str | None) -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    assert engine.interact(phrase).output == expected
