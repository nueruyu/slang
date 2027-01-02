import json
from dataclasses import replace
from math import log2
from pathlib import Path

import pytest
from slang_core.semantic import TurnProjections, match_terms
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


def test_typical_settings_are_attributes_independent_of_classification():
    space = load_knowledge(_ROOT / "datasets/spatial-world").space
    contexts = {c.id for c in space.concepts.values() if "typical_context" in c.labels}
    for concept in space.concepts.values():
        assert concept.labels.isdisjoint(contexts), concept.id
        assert set(concept.attributes.get("typical_context", {})) <= contexts
    projections = TurnProjections(space)
    # Spatial overlap and one shared setting are the only common evidence.
    fit = match_terms(projections, "cup", "kitchen")
    context = -log2(0.2 * 0.05)
    mobility = -log2(0.2 * 0.2)
    cup = -log2(0.2 * 0.5 * 0.5 * 0.001)
    kitchen = -log2(0.2 * 0.2 * 0.05)
    assert fit.score == pytest.approx(2 ** -(cup - (1 - log2(0.2))))
    # Kitchen lacks mobility. Its setting bit cannot fill the gap.
    assert fit.specificity == pytest.approx(
        (kitchen - 1 + context) / (cup + context + mobility)
    )
    assert match_terms(projections, "cup", "kitchen", "typical_context").score == 1
    assert match_terms(projections, "cup", "kitchen", "cup").score == pytest.approx(
        2 ** -(cup - 2)
    )


def test_unknown_word_does_not_invent_a_modifier_operation() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("unrecognized ball")

    assert result.execution.readings
    assert all(not r.operations for r in result.execution.readings if r.viable)
    assert not result.unrecognized_words
    assert not result.execution.published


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
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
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


def test_ambiguous_subject_can_answer_when_one_outcome_leads():
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("mouse belongs in office")
    assert engine.interact("mouse home?").output == "office"
    result = engine.interact("computer-mouse home?")
    assert result.output == "office"
    leader, *others = result.execution.candidates
    assert all(leader.weight > other.weight > 0 for other in others)
    assert any(c.value is None for c in others)


def test_determiner_preserves_the_destination_and_all_ambiguous_readings(
    declared_engine,
):
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    engine = declared_engine(knowledge)
    assert engine.interact("ball move to the kitchen").output is None
    assert engine.interact("ball where?").output == "kitchen"
    bare = declared_engine(knowledge)
    explicit = declared_engine(knowledge)
    bare.interact("coin at bank")
    result = explicit.interact("coin at the bank")
    assert result.execution.published and result.execution.unresolved
    from collections import Counter

    assert Counter(explicit.memory.branches) == Counter(bare.memory.branches)


def test_accepted_ambiguity_is_silent_but_unanswered_questions_are_explicit():
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("mouse is white")
    assert result.termination == "end" and result.output is None
    assert result.execution.unresolved and result.execution.published
    assert len(engine.memory.branches) > 1
    # Use an unobserved subject to test the unanswered-query contract.
    # The observed mouse can have a leading answer despite other worlds.
    assert engine.interact("ball what-color?").output == "unknown"


@pytest.mark.parametrize("multiple_senses", [False, True])
def test_known_concept_can_acquire_an_undeclared_attribute(multiple_senses) -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    if not multiple_senses:
        knowledge = replace(
            knowledge,
            lexicon=Lexicon(
                {**knowledge.lexicon.entries, "move": (LexicalSense("move", 1),)}
            ),
        )
    engine = Engine(knowledge)
    assert engine.interact("blue move to kitchen").execution.published
    assert any(
        engine.memory.heap.read("blue", "location", local) == "kitchen"
        for local, _ in engine.memory.worlds()
    )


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
    known = {
        place: support.weight
        for patch, support in state.branches
        for place in ("bank_building", "bank_riverside")
        if patch == frozenset({(("coin", "location"), place)})
    }
    assert set(known) == {"bank_building", "bank_riverside"}
    assert known["bank_building"] / known["bank_riverside"] == pytest.approx(
        0.51 / 0.49
    )
    assert state.heap.read("coin", "location") is None


@pytest.mark.parametrize(
    "question", ["mouse what-color?", "computer-mouse what-color?"]
)
def test_output_uses_the_leading_world_without_requiring_consensus(question):
    from math import log

    from slang_core.memory import Support

    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.memory.publish_branches(
        [
            (
                frozenset({(("mouse_device", "color_value"), "white")}),
                Support(log(0.8)),
            ),
            (frozenset({(("mouse_animal", "color_value"), "blue")}), Support(log(0.2))),
        ]
    )
    result = engine.interact(question)
    assert result.output == "white"
    assert any(c.value != "white" for c in result.execution.candidates)


def test_rendering_fallback_does_not_inject_a_predicted_concept() -> None:
    knowledge = load_knowledge(_MINIMAL / "knowledge.json")
    engine = Engine(knowledge)
    result = engine.infer("unrecognized ball")
    assert result.output is None and result.concepts == ()
    # Rendering fallback is conditional on abstention; a new-concept expression
    # can legitimately finish silently without requesting a fallback.
    result = replace(result, termination="abstained")
    assert engine.render(result) == "unknown"
    assert engine.render(result, fallback="Please clarify") == "Please clarify"
    assert not result.execution.published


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


@pytest.mark.parametrize("subject", ["cup", "ball"])
def test_unknown_token_cannot_change_an_existing_value(subject):
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact(f"{subject} is red")
    assert engine.interact(f"{subject} what-color?").output == "red"
    before = engine.memory.branches
    result = engine.interact(f"{subject} zzq blue")
    assert engine.memory.branches is before
    assert not result.execution.published
    assert engine.interact(f"what-color is {subject}?").output == "red"


def test_assignment_keeps_the_destination_reference_and_filters_each_reading():
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    engine.interact("kitchen at garden")
    result = engine.interact("ball move to kitchen")
    assert result.execution.published
    state = engine.memory
    assert any(
        state.heap.read("ball_sphere", "location", local) == "kitchen"
        for local, _ in state.worlds()
    )
    assert any(
        state.heap.read("ball_event", "location", local) == "kitchen"
        for local, _ in state.worlds()
    )
    # The operand is a reference, not its own location attribute.
    assert engine.interact("kitchen where?").output == "garden"
    assert engine.interact("ball move to red").execution.published
    assert any(
        state.heap.read("ball_sphere", "location", local) == "red"
        for local, _ in state.worlds()
    )


def test_classification_and_attribute_values_are_independent():
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    space = knowledge.space
    for subject, parent, axis, value in [
        ("teacher_person", "person", "occupation", "teacher"),
        ("child_person", "person", "age", "child"),
        ("cup", "artifact", "mobility", "movable"),
        ("kitchen", "location", "setting", "indoor"),
    ]:
        assert space.has_axis(subject, parent)
        assert not space.has_axis(subject, value)
        assert not space.has_axis(value, parent)
        assert space.has_axis(value, axis)
        assert (axis, value) in space.properties(subject)
    for subject in ("alice", "bob"):
        assert space.concepts[subject].labels == {"person"}
    assert not space.has_axis("light_radiation", "brightness")
    assert not space.has_axis("hard_solid", "material")
    assert not space.has_axis("color_query", "color_value")


def test_shape_describes_an_object_without_inheriting_from_it():
    space = load_knowledge(_MINIMAL / "knowledge.json").space
    for subject, value in (("ball", "sphere_shape"), ("box", "container_shape")):
        assert space.concepts[subject].labels == {"physical_object"}
        assert ("shape", value) in space.properties(subject)
        assert not space.has_axis(value, "physical_object")
