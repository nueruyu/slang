import json
from dataclasses import replace
from pathlib import Path

import pytest

from slang import Engine, load_knowledge
from slang.inference import InferencePolicy
from slang.language import LexicalSense, Lexicon

# Keep the original targets executable. An unexpected recovery requires
# removing the mark so that subsequent regressions fail CI.
_direction = pytest.mark.xfail(strict=True, raises=AssertionError, reason="Direction evidence")
_uncertainty = pytest.mark.xfail(strict=True, raises=AssertionError, reason="Unresolved input")


_ROOT = Path(__file__).resolve().parents[2]
_MINIMAL = _ROOT / "examples/minimal-world"
_CASES = json.loads((_MINIMAL / "cases/challenge/location.json").read_text())

@pytest.mark.parametrize("case", [
    pytest.param(
        case, id=case["id"],
        marks=_uncertainty if case["id"] == "unrelated-observation" else (),
    )
    for case in _CASES
])
def test_abstract_patterns_without_concrete_answers(case: dict) -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    for turn in case["turns"]:
        result = engine.interact(turn["text"])
        if turn["output"] is None and result.output is not None:
            pytest.fail(f"Unexpected observation result for {turn['text']}")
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


def test_structured_dataset_uses_alignment_paths() -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    engine = Engine(knowledge, policy=InferencePolicy(retrieval_limit=32))
    result = engine.interact("notebook at office")

    assert result.predictions
    assert result.predictions[0].levels
    assert result.termination in {"end", "abstained", "limit"}
    assert knowledge.alignment_paths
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


@pytest.mark.parametrize(("typical_first", "question", "answer"), [
    (True, "fish home?", "pond"),
    (False, "fish home?", "pond"),
    (True, "fish where?", "river"),
    (False, "fish where?", "river"),
])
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
    pytest.param("ball move from a", "unknown", marks=_direction),
])
def test_location_is_constrained_by_the_observed_relation(event: str, answer: str) -> None:
    engine = Engine(load_knowledge(_MINIMAL / "knowledge.json"))
    assert engine.interact(event).output is None
    assert engine.interact("ball where?").output == answer


def test_reordering_preserves_fine_support_and_blends_each_layout_once() -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")

    def support(event: str) -> float:
        engine = Engine(knowledge)
        engine.interact(event)
        answer = engine.interact("ball where?")
        assert answer.output == "b"
        prediction = answer.predictions[0]
        # Coarse clusters can differ when constituents change places.
        groups = [g for level in prediction.levels for g in level.retained
                  if "b" in g.members and g.context_fit.agreement is not None]
        mass = sum(g.context_fit.specificity for g in groups)
        expected = sum(g.raw_support * g.context_fit.specificity for g in groups) / mass
        assert prediction.candidates[0].context_support == pytest.approx(expected)
        return groups[-1].raw_support

    assert support("ball move from a to b") == support("ball move to b from a")


@_uncertainty
def test_rejected_input_is_visible_in_history_but_cannot_ground_an_answer() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("bedroom move to pond")
    assert result.output == "unknown"
    assert engine.memory.context(32)[1][0].concept_id == "bedroom"
    assert engine.interact("bedroom where?").output == "unknown"


@_uncertainty
def test_context_can_break_a_tie_between_supported_senses() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("crane belongs in harbor")
    assert result.output == "unknown"
    assert engine.interact("crane belongs in wetland").output is None


@pytest.mark.parametrize(("phrase", "expected"), [
    pytest.param("ball move to the guitar", "unknown", marks=_uncertainty),
    ("ball move to the kitchen", None),
    pytest.param("coin at the bank", "unknown", marks=_uncertainty),
])
def test_input_evidence_skips_incomparable_modifiers(phrase: str, expected: str | None) -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    assert engine.interact(phrase).output == expected


@pytest.mark.parametrize("minimum", [0.0, 0.7])
def test_sparse_modifier_has_no_movable_evidence(minimum) -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    policy = InferencePolicy(minimum_agreement=minimum)
    prediction = Engine(knowledge, policy=policy).interact("blue move to kitchen").predictions[0]
    assert prediction.refinements and prediction.candidates
    # Neither requested coordinate is active. No explicit zero row is stored.
    assert not any(t.concept_id == "blue" and "movable" in t.axes
                   for t in prediction.interpretations)


@_uncertainty
@pytest.mark.parametrize("multiple_senses", [False, True])
def test_unexplained_input_should_abstain_even_with_permissive_completion(multiple_senses) -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    if not multiple_senses:
        knowledge = replace(knowledge, lexicon=Lexicon({
            **knowledge.lexicon.entries, "move": (LexicalSense("move", 1),)
        }))
    engine = Engine(knowledge,
                    policy=InferencePolicy(minimum_agreement=0.0))
    assert engine.interact("blue move to kitchen").output == "unknown"


def test_competing_patterns_do_not_veto_a_supported_explanation() -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    result = Engine(knowledge).interact("ball move from a to b")
    traces = [t for path in result.predictions[0].alternatives for t in path.interpretations]
    assert not any(t.concept_id == "from" and "destination" in t.axes for t in traces)
    assert any(t.concept_id == "from" and t.score > 0 for t in traces)
    # Only the nominal half of the two requested axes is active.
    event = next(t for t in traces if t.concept_id == "ball_event" and "movable" in t.axes)
    assert event.fit.coverage == 0.5
    assert event.fit.agreement == 1
    assert any(t.concept_id == "ball_sphere" and t.score > 0 for t in traces)
    assert result.output is None


def test_sequence_cannot_reach_across_a_turn_boundary() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("blue")
    result = engine.interact("move to kitchen")
    traces = result.predictions[0].interpretations
    # A local match with the first turn's output marker is valid. No cue may
    # connect the two turns across the intervening end marker.
    move = next(t.position for t in traces if t.concept_id == "move")
    blue = next(t.position for t in traces if t.concept_id == "blue")
    assert all(pos < move for t in traces if t.position == blue for pos in t.cue_positions)
    assert all(pos > blue for t in traces if t.position >= move for pos in t.cue_positions)


def test_nearby_senses_remain_in_the_observation() -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    entries = dict(knowledge.lexicon.entries)
    entries["bank"] = (
        LexicalSense("bank_building", 0.51),
        LexicalSense("bank_riverside", 0.49),
    )
    knowledge = replace(knowledge, lexicon=Lexicon(entries))
    exact = InferencePolicy(feedback_iterations=0)
    engine = Engine(knowledge, policy=exact)
    engine.interact("coin at bank")
    assert entries["bank"] in engine.memory.context(32)


@pytest.mark.parametrize(("question", "answer"), [
    ("mouse what-color?", "white"),
    pytest.param("computer-mouse what-color?", "unknown", marks=_uncertainty),
])
def test_output_depends_on_agreement_across_retained_senses(
    question: str, answer: str,
) -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("mouse is white")
    result = engine.interact(question)
    assert result.output == answer


def test_rendering_fallback_does_not_inject_a_predicted_concept() -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    result = engine.infer("unrecognized ball")
    history = engine.memory.context(32)
    assert result.output is None and result.concepts == ()
    assert engine.render(result) == "unknown"
    assert engine.render(result, fallback="Please clarify") == "Please clarify"
    assert engine.memory.context(32) == history
    assert all(s.concept_id != knowledge.unknown_response for choices in history for s in choices)


def test_explicit_uncertainty_is_an_ordinary_prediction() -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    result = engine.infer("ball where?")
    assert result.termination == "end"
    assert result.concepts == (knowledge.unknown_response,)
    assert engine.render(result, fallback="Please clarify") == "unknown"


def test_location_evidence_survives_a_difference_in_noun_sense() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("key at office")
    engine.interact("drum is at library")
    prediction = engine.interact("where is key?").predictions[0]
    mixed = next(
        path for path in prediction.alternatives
        if tuple(key for _, key in path.choices) == ("key_lock", "key_importance")
    )
    # Abstract overlap survives across senses but supports less than identity.
    fine = next(item for item in mixed.levels[-1].retained if "office" in item.members)
    consistent = next(
        path for path in prediction.alternatives
        if tuple(key for _, key in path.choices) == ("key_lock", "key_lock")
    )
    same = next(item for item in consistent.levels[-1].retained if "office" in item.members)
    assert 0 < fine.raw_support < same.raw_support


def test_weak_abstract_overlap_has_less_support_than_a_location_query() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("fish at river")
    prediction = engine.interact("fish home?").predictions[0]
    candidates = {item.concept_id: item for item in prediction.candidates}
    river = candidates["river"]
    # Both cues have some shared axes. Coverage alone cannot tell them apart.
    assert river.context_fit.coverage == 1
    fine = next(group for group in prediction.levels[-1].retained if "river" in group.members)
    assert fine.context_fit == river.context_fit
    other = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    other.interact("fish at river")
    location = other.interact("fish where?").predictions[0]
    direct = next(group for group in location.levels[-1].retained if "river" in group.members)
    assert 0 < fine.raw_support < direct.raw_support
    assert candidates["unknown"].context_fit.agreement is None
    assert candidates["unknown"].context_fit.coverage == 0


@pytest.mark.parametrize(("history", "answer"), [
    (("dog at garden", "dog at forest"), "forest"),
    (("dog at forest", "dog at garden"), "garden"),
    (("dog at garden", "dog at forest", "dog at garden"), "garden"),
    (("the dog moved to the garden from the forest",), "garden"),
    pytest.param(("the dog moved from the forest to the garden",), "garden", marks=_direction),
    pytest.param(("dog move from forest",), "unknown", marks=_direction),
    pytest.param(("dog at forest", "dog move from forest"), "unknown", marks=_direction),
])
def test_order_controls_current_location(history: tuple[str, ...], answer: str) -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    for observation in history:
        result = engine.interact(observation)
        if result.output is not None or result.termination != "end":
            pytest.fail(f"Unexpected observation result for {observation}")
    assert engine.interact("dog where?").output == answer


@pytest.mark.parametrize("distractor", ["library", "garden"])
def test_unrelated_location_does_not_replace_destination(distractor):
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    assert engine.interact("rabbit move from forest to school").output is None
    assert engine.interact(f"drum is at {distractor}").output is None
    assert engine.interact("rabbit where?").output == "school"


@_uncertainty
def test_latest_color_survives_a_change_in_wording():
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("ball is red")
    if engine.interact("ball what-color?").output != "red":
        pytest.fail("The initial color was not retrieved")
    engine.interact("ball color blue")
    assert engine.interact("what-color is ball?").output == "blue"
