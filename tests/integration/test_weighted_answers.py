from dataclasses import replace
from math import exp, log

import pytest

from slang import Engine, load_knowledge
from slang.language import LexicalSense, Lexicon


@pytest.fixture(scope="module")
def world():
    return load_knowledge("datasets/spatial-world")


def weights(engine, question):
    result = engine.interact(question)
    return {c.value: c.weight for c in result.execution.candidates}


@pytest.mark.parametrize("confidence", [0, 0.5, 1])
def test_measured_evidence_and_unanswered_mass_are_preserved(world, confidence):
    engine = Engine(world)
    result = engine.interact("mouse belongs in office", confidence=confidence)
    assert result.execution.unresolved
    expected = exp(confidence) / (1 + exp(confidence))
    assert weights(engine, "computer-mouse home?") == pytest.approx(
        {"office": expected, None: 1 - expected}
    )
    assert engine.interact("computer-mouse home?").output == "unknown"
    assert weights(engine, "mouse home?") == {"office": 1}
    assert not engine.memory.state(world).heap.has_facts("mouse_device")


def test_prior_is_counted_once_for_a_shared_subject(world):
    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = Engine(knowledge)
    result = engine.interact("mouse belongs in office")
    assert sorted(
        r.formation.log_prior for r in result.execution.readings
    ) == pytest.approx([log(0.2), log(0.8)])
    expected = 0.2 * exp(1) / (0.2 * exp(1) + 0.8)
    assert weights(engine, "computer-mouse home?")["office"] == pytest.approx(expected)


def test_replay_is_idempotent_across_dialogue_engines(world):
    engine = Engine(world)
    engine.interact("mouse belongs in office", observation_id="first")
    state = engine.memory.state(world)
    before = state.pending
    resumed = Engine(world, engine.memory)
    duplicate = resumed.interact("mouse belongs in office", observation_id="first")
    assert duplicate.execution.duplicate
    assert state.pending is before
    assert (
        not Engine(world)
        .interact("mouse belongs in office", observation_id="first")
        .execution.duplicate
    )


def test_a_simultaneous_set_is_one_answer(world):
    engine = Engine(world)
    engine.interact("cup is blue")
    engine.interact("cup is red")
    assert weights(engine, "cup what-color?") == {frozenset({"red", "blue"}): 1}


def test_question_priors_distribute_mass_among_supported_answers(world):
    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = Engine(knowledge)
    state = engine.memory.state(knowledge)
    state.publish(
        [
            {
                ("mouse_device", "location"): "office",
                ("mouse_animal", "location"): "garden",
            }
        ]
    )
    assert weights(engine, "mouse where?") == pytest.approx(
        {"office": 0.2, "garden": 0.8}
    )


@pytest.mark.parametrize("confidence", [-1, 1.5, float("inf"), float("nan")])
def test_invalid_confidence_cannot_change_memory(world, confidence):
    engine = Engine(world)
    with pytest.raises(ValueError, match="confidence"):
        engine.interact("mouse belongs in office", confidence=confidence)
    assert not engine.memory.state(world).pending


def test_merged_alternatives_and_distinct_answers_keep_their_mass(world):
    from slang.memory import Support

    engine = Engine(world)
    state = engine.memory.state(world)
    state.publish_branches(
        [
            (
                frozenset(
                    {(("cup", "location"), "kitchen"), (("cup", "color_value"), "red")}
                ),
                Support(log(0.5)),
            ),
            (
                frozenset(
                    {(("cup", "location"), "garden"), (("cup", "color_value"), "red")}
                ),
                Support(log(0.3)),
            ),
            (
                frozenset(
                    {(("cup", "location"), "kitchen"), (("cup", "color_value"), "blue")}
                ),
                Support(log(0.2)),
            ),
        ]
    )
    assert weights(engine, "cup where?") == pytest.approx(
        {"kitchen": 0.7, "garden": 0.3}
    )
    assert weights(engine, "red cup where?") == pytest.approx(
        {"kitchen": 0.5, "garden": 0.3, None: 0.2}
    )


def test_different_updates_are_not_joined_on_word_alone(world):
    engine = Engine(world)
    engine.interact("mouse belongs in office", observation_id="one")
    engine.interact("mouse belongs in forest", observation_id="two")
    office, forest = engine.memory.state(world).pending
    for group, place, favored in [
        (office, "office", "mouse_device"),
        (forest, "forest", "mouse_animal"),
    ]:
        assert group[
            frozenset({((favored, "home_relation"), place)})
        ].weight == pytest.approx(exp(1) / (1 + exp(1)))
