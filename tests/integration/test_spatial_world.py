import json
from dataclasses import replace
from pathlib import Path

import pytest
from evals.references import fixed_descriptions
from slang_language import Engine, load_knowledge
from slang_language.language import LexicalSense, Lexicon

_ROOT = Path(__file__).resolve().parents[2]
_MINIMAL = _ROOT / "examples/minimal-world"
_CASES = json.loads((_MINIMAL / "cases/challenge/location.json").read_text())


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["id"])
def test_minimal_dialogue(case: dict) -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    for turn in case["turns"]:
        result = engine.interact(turn["text"])
        if turn["output"] is None and result.output is not None:
            pytest.fail(f"Unexpected observation result for {turn['text']}")
        assert result.output == turn["output"], (turn["text"], result.execution)
        assert result.execution is not None


def test_unrecognized_input_does_not_execute() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("unrecognized ball")

    assert result.output == "unknown"
    assert result.termination == "unknown_input"
    assert result.unrecognized_words == ("unrecognized",)
    assert result.execution is None


def test_color_question_distinguishes_gold_from_the_material() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("coin is gold")
    assert engine.interact("coin what-color?").concepts == ("gold_color",)


@pytest.mark.parametrize("target_first", [True, False])
def test_shared_copula_does_not_outweigh_the_queried_noun(target_first: bool) -> None:
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    observations = ["key at office", "drum is at library"]
    for text in observations if target_first else reversed(observations):
        assert engine.interact(text).output is None
    result = engine.interact("where is key?")
    assert result.concepts == ("office",)
    assert result.termination == "end"


@pytest.mark.parametrize(
    ("typical_first", "question", "answer"),
    [
        (True, "fish home?", "pond"),
        (False, "fish home?", "pond"),
        (True, "fish where?", "river"),
        (False, "fish where?", "river"),
    ],
)
def test_relation_evidence_survives_both_observation_orders(
    typical_first: bool,
    question: str,
    answer: str,
) -> None:
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    observations = ["fish belongs in pond", "fish at river"]
    for text in observations if typical_first else reversed(observations):
        assert engine.interact(text).output is None
    result = engine.interact(question)
    assert result.concepts == (answer,)
    assert result.termination == "end"


@pytest.mark.parametrize(
    ("event", "answer"),
    [
        ("ball move to b from a", "b"),
        pytest.param("ball move from a", "unknown"),
    ],
)
def test_location_is_constrained_by_the_observed_relation(
    event: str, answer: str
) -> None:
    engine = Engine(load_knowledge(_MINIMAL / "knowledge.json"))
    assert engine.interact(event).output is None
    assert engine.interact("ball where?").output == answer


def test_ambiguous_subject_can_answer_only_what_the_alternatives_share():
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    engine.interact("mouse belongs in office")
    assert engine.interact("mouse home?").output == "office"
    assert engine.interact("computer-mouse home?").output == "unknown"


def test_determiner_preserves_the_destination_and_all_ambiguous_readings():
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    engine = Engine(knowledge)
    assert engine.interact("ball move to the kitchen").output is None
    assert distribution_for(engine, "ball where?")["kitchen"] > 0.5
    bare = Engine(knowledge)
    explicit = Engine(knowledge)
    bare.interact("coin at bank")
    result = explicit.interact("coin at the bank")
    assert result.execution.published and result.execution.unresolved

    assert distribution_for(explicit, "coin where?") == pytest.approx(
        distribution_for(bare, "coin where?")
    )
    assert set(distribution_for(bare, "coin where?")) == {
        None,
        "bank_building",
        "bank_riverside",
    }


def distribution_for(engine, question):
    from collections import defaultdict

    answers = engine.interact(question).execution.candidates
    weights = defaultdict(float)
    for candidate in answers:
        weights[engine.answer_label(candidate.value)] += candidate.weight
    assert sum(weights.values()) == pytest.approx(1)
    return dict(weights)


def test_accepted_ambiguity_is_silent_but_unanswered_questions_are_explicit():
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    result = engine.interact("mouse is white")
    assert result.termination == "end" and result.output is None
    assert result.execution.unresolved and result.execution.published
    assert len(engine.memory.branches[0]) == 2
    assert engine.interact("computer-mouse what-color?").output == "unknown"


@pytest.mark.parametrize("multiple_senses", [False, True])
def test_unexplained_input_should_abstain(multiple_senses) -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    if not multiple_senses:
        knowledge = replace(
            knowledge,
            lexicon=Lexicon(
                {**knowledge.lexicon.entries, "move": (LexicalSense("move", 1),)}
            ),
        )
    engine = Engine(knowledge)
    assert engine.interact("blue move to kitchen").output == "unknown"


def test_binding_cannot_reach_across_turns():
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("cup")
    engine.interact("move to kitchen")
    assert engine.interact("cup where?").output == "unknown"


def test_nearby_senses_remain_independent() -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    entries = dict(knowledge.lexicon.entries)
    entries["bank"] = (
        LexicalSense("bank_building", 0.51),
        LexicalSense("bank_riverside", 0.49),
    )
    knowledge = replace(knowledge, lexicon=Lexicon(entries))
    engine = Engine(knowledge)
    engine.interact("coin at bank")
    state = engine.memory
    weights = distribution_for(engine, "coin where?")
    assert weights["bank_building"] > weights["bank_riverside"] > 0
    assert state.heap.read("coin", "location") is None


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("mouse what-color?", "white"),
        pytest.param("computer-mouse what-color?", "unknown"),
    ],
)
def test_output_depends_on_agreement_across_retained_senses(
    question: str,
    answer: str,
) -> None:
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    engine.interact("mouse is white")
    result = engine.interact(question)
    assert result.output == answer


def test_rendering_fallback_does_not_inject_a_predicted_concept() -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    result = engine.infer("unrecognized ball")
    assert result.output is None and result.concepts == ()
    assert engine.render(result) == "unknown"
    assert engine.render(result, fallback="Please clarify") == "Please clarify"
    assert result.execution is None


def test_explicit_uncertainty_is_an_ordinary_prediction() -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    result = engine.infer("ball where?")
    assert result.termination == "end"
    assert result.concepts == (knowledge.unknown_response,)
    assert engine.render(result, fallback="Please clarify") == "unknown"


@pytest.mark.parametrize(
    ("history", "answer"),
    [
        (("dog at garden", "dog at forest"), "forest"),
        (("dog at forest", "dog at garden"), "garden"),
        (("dog at garden", "dog at forest", "dog at garden"), "garden"),
        (("the dog moved to the garden from the forest",), "garden"),
        pytest.param(("the dog moved from the forest to the garden",), "garden"),
        pytest.param(("dog move from forest",), "unknown"),
        pytest.param(("dog at forest", "dog move from forest"), "unknown"),
    ],
)
def test_order_controls_current_location(history: tuple[str, ...], answer: str) -> None:
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    for observation in history:
        result = engine.interact(observation)
        if result.output is not None or result.termination != "end":
            pytest.fail(f"Unexpected observation result for {observation}")
    assert engine.interact("dog where?").output == answer


@pytest.mark.parametrize("distractor", ["library", "garden"])
def test_unrelated_location_does_not_replace_destination(distractor):
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    assert engine.interact("rabbit move from forest to school").output is None
    assert engine.interact(f"drum is at {distractor}").output is None
    assert engine.interact("rabbit where?").output == "school"


@pytest.mark.parametrize("subject", ["cup", "ball"])
def test_unknown_token_cannot_change_an_existing_value(subject):
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact(f"{subject} is red")
    assert engine.interact(f"{subject} what-color?").output == "red"
    result = engine.interact(f"{subject} zzq blue")
    assert result.unrecognized_words == ("zzq",)
    assert engine.interact(f"what-color is {subject}?").output == "red"


def test_assignment_keeps_the_destination_reference_and_filters_each_reading():
    engine = Engine(
        fixed_descriptions(load_knowledge(_ROOT / "datasets/spatial-world"))
    )
    engine.interact("kitchen at garden")
    result = engine.interact("ball move to kitchen")
    assert result.execution.committed == {(("ball_sphere", "location"), "kitchen")}
    state = engine.memory
    assert not state.branches
    assert state.heap.read("ball_event", "location") is None
    assert engine.interact("ball move to red").output == "unknown"
    assert engine.interact("ball where?").output == "kitchen"
    assert engine.interact("kitchen where?").output == "garden"


def test_open_nouns_keep_both_locations_and_the_unknown_identity():
    world = load_knowledge(_ROOT / "datasets/spatial-world")
    engine = Engine(world)
    engine.interact("cup at kitchen")
    update = engine.interact("red cup at garden")
    assert update.execution.unresolved
    answer = engine.interact("cup where?")
    assert answer.output == "unknown"
    weights = distribution_for(engine, "cup where?")
    assert {"kitchen", "garden", None} <= weights.keys()
    assert all(v > 0 for v in weights.values())


@pytest.mark.parametrize("word", ["it", "this", "that"])
def test_standard_vocabulary_substitutes_an_existing_referent(word):
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("cup is red")
    engine.interact(f"{word} at garden")
    assert distribution_for(engine, "that red cup where?")["garden"] > 0.5
    assert len(engine.memory.heap.instances("cup")) == 1


def test_destination_can_itself_be_an_existing_or_new_individual():
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("kitchen at garden")
    engine.interact("cup at kitchen")
    result = engine.interact("cup where?")
    assert result.output == "unknown"
    candidates = result.execution.candidates
    destinations = {
        c.value for c in candidates if engine.answer_label(c.value) == "kitchen"
    }
    assert destinations == {"kitchen", *engine.memory.heap.instances("kitchen")}
    assert engine.interact("kitchen where?").output == "unknown"


def test_open_operands_keep_the_two_destinations_in_either_order():
    world = load_knowledge(_ROOT / "datasets/spatial-world")
    turns = ["key at office", "drum is at library"]
    for order in (turns, reversed(turns)):
        engine = Engine(world)
        for turn in order:
            engine.interact(turn)
        assert {"office", "library", None} <= distribution_for(
            engine, "where is key?"
        ).keys()
