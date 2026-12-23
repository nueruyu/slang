from dataclasses import replace
from math import exp, log

import pytest
from slang_core.scoring import Comparison
from slang_core.semantic import SemanticSpace, TurnProjections
from slang_language import Engine, load_knowledge
from slang_language.language import LexicalSense, Lexicon


@pytest.fixture(scope="module")
def world():
    # Specify both evidence and distractors in the fixture. Numeric
    # invariants must not depend on learned or edited world associations.
    knowledge = load_knowledge("datasets/spatial-world")
    concepts = dict(knowledge.concepts)
    for left, right, axis in (
        ("mouse_device", "office", "context_office"),
        ("mouse_animal", "forest", "context_woodland"),
    ):
        for key, labels in (
            (left, {"physical_object", "movable", axis}),
            (right, {"location", axis}),
        ):
            scales = {p: concepts[key].scales[p] for p in labels}
            concepts[key] = replace(concepts[key], labels=labels, scales=scales)
    return replace(knowledge, space=SemanticSpace(tuple(concepts.values())))


def context_score(world, subject, place):
    return Comparison.compare(
        TurnProjections(world.space), subject, place, "typical_context"
    ).contribution


def context_share(world, axis="context_office", *, confidence=1, prior=0.5):
    preferred, other, place = {
        "context_office": ("mouse_device", "mouse_animal", "office"),
        "context_woodland": ("mouse_animal", "mouse_device", "forest"),
    }[axis]
    advantage = context_score(world, preferred, place) - context_score(
        world, other, place
    )
    support = prior * exp(confidence * advantage)
    return support / (support + (1 - prior))


def weights(engine, question):
    result = engine.interact(question)
    return {c.value: c.weight for c in result.execution.candidates}


@pytest.mark.parametrize("confidence", [0, 0.5, 1])
def test_measured_evidence_and_unanswered_mass_are_preserved(world, confidence):
    engine = Engine(world)
    result = engine.interact("mouse belongs in office", confidence=confidence)
    assert result.execution.unresolved
    expected = context_share(world, confidence=confidence)
    assert weights(engine, "computer-mouse home?") == pytest.approx(
        {"office": expected, None: 1 - expected}
    )
    assert engine.interact("computer-mouse home?").output == (
        "office" if confidence else "unknown"
    )
    assert weights(engine, "mouse home?") == {"office": 1}
    assert not engine.memory.heap.has_facts("mouse_device")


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
    expected = context_share(world, prior=0.2)
    assert weights(engine, "computer-mouse home?")["office"] == pytest.approx(expected)


def test_replay_is_idempotent_across_dialogue_engines(world):
    engine = Engine(world)
    engine.interact("mouse belongs in office", observation_id="first")
    state = engine.memory
    before = state.branches
    resumed = Engine(world, engine.memory)
    duplicate = resumed.interact("mouse belongs in office", observation_id="first")
    assert duplicate.execution.duplicate
    assert state.branches is before
    assert (
        not Engine(world)
        .interact("mouse belongs in office", observation_id="first")
        .execution.duplicate
    )


def test_a_simultaneous_set_is_one_answer(world):
    engine = Engine(world)
    engine.interact("cup is blue")
    engine.interact("cup is red")
    both = frozenset({"red", "blue"})
    answers = weights(engine, "cup what-color?")
    assert set(answers) == {both, "red", "blue"}
    state = engine.memory
    key = ("cup", "color_value")
    reuse = sum(
        s.weight for p, s in state.snapshots({key}).items() if dict(p)[key] == both
    )
    assert 0 < reuse < 1
    assert answers == pytest.approx(
        {both: reuse, "red": (1 - reuse) / 2, "blue": (1 - reuse) / 2}
    )


def test_question_priors_distribute_mass_among_supported_answers(world):
    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = Engine(knowledge)
    state = engine.memory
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
    assert not engine.memory.branches


def test_merged_alternatives_and_distinct_answers_keep_their_mass(world):
    from slang_core.memory import Support

    engine = Engine(world)
    state = engine.memory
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


@pytest.mark.parametrize(
    "place,favored", [("office", "mouse_device"), ("forest", "mouse_animal")]
)
def test_independent_contexts_in_separate_dialogues(world, place, favored):
    engine = Engine(world)
    engine.interact(f"mouse belongs in {place}")
    (group,) = engine.memory.branches
    axis = "context_office" if place == "office" else "context_woodland"
    assert group[
        frozenset({((favored, "home_relation"), place)})
    ].weight == pytest.approx(context_share(world, axis))


def test_opposing_evidence_keeps_both_context_strengths_and_subjects(world):
    engine = Engine(world)
    engine.interact("mouse belongs in office")
    engine.interact("mouse belongs in forest")
    state = engine.memory

    def marginal(turn, concept):
        total = 0.0
        for group in state.branches:
            for support in group.values():
                for path in support.paths():
                    for evidence in path.evidence:
                        if evidence.turn == turn:
                            ((address, _),) = evidence.gains
                            if concept in state.heap.origin(address).labels:
                                total += path.weight
        return total

    assert marginal(1, "mouse_device") == pytest.approx(context_share(world))
    assert marginal(2, "mouse_animal") == pytest.approx(
        context_share(world, "context_woodland")
    )
    engine.interact("mouse at garden")

    def gain(subject):
        return exp(
            sum(context_score(world, subject, place) for place in ("office", "forest"))
        )

    device, animal = gain("mouse_device"), gain("mouse_animal")
    share = device / (device + animal)
    assert weights(engine, "computer-mouse where?") == pytest.approx(
        {"garden": share, None: 1 - share}
    )
    keys = {("mouse_device", "home_relation"), ("mouse_animal", "home_relation")}
    # Both same-address overwrites and distinct-address histories survive.
    assert {
        (
            dict(p)["mouse_device", "home_relation"],
            dict(p)["mouse_animal", "home_relation"],
        )
        for p in state.snapshots(keys)
    } == {
        ("forest", None),
        (None, "forest"),
        ("office", "forest"),
        ("forest", "office"),
        ("office", None),
        (None, "office"),
    }


def test_context_follows_addresses_across_aliases_and_attributes(world):
    knowledge = replace(
        world,
        lexicon=Lexicon(
            {**world.lexicon.entries, "alias": world.lexicon.entries["mouse"]}
        ),
    )
    engine = Engine(knowledge)
    engine.interact("mouse belongs in office", confidence=0.5, observation_id="a")
    resumed = Engine(knowledge, engine.memory)
    resumed.interact("alias belongs in office", observation_id="a")
    resumed.interact("alias at garden")
    expected = context_share(world, confidence=0.5)
    assert weights(resumed, "computer-mouse where?") == pytest.approx(
        {"garden": expected, None: 1 - expected}
    )
    resumed.interact("alias belongs in office", confidence=0.5)
    resumed.interact("mouse is white")
    assert weights(resumed, "computer-mouse what-color?")["white"] == pytest.approx(
        context_share(world)
    )
    assert resumed.interact("computer-mouse what-color?").output == "unknown"


def test_new_question_uses_context_without_reinforcing_it(world):
    engine = Engine(world)
    state = engine.memory
    state.publish(
        [
            {
                ("mouse_device", "location"): "garden",
                ("mouse_animal", "location"): "forest",
            }
        ]
    )
    engine.interact("mouse belongs in office")
    for _ in range(2):
        assert weights(engine, "mouse where?") == pytest.approx(
            {"garden": context_share(world), "forest": 1 - context_share(world)}
        )


def test_prior_is_not_relearned_from_a_neutral_turn(world):
    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = Engine(knowledge)
    engine.interact("mouse belongs in office")
    engine.interact("mouse at kitchen")
    engine.interact("mouse is white")
    assert weights(engine, "computer-mouse what-color?")["white"] == pytest.approx(
        context_share(world, prior=0.2)
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_context_can_arrive_later_without_repeating_a_factor_in_joint_history(
    world, reverse
):
    engine = Engine(world)
    turns = ["mouse belongs in office", "mouse at garden"]
    for turn in reversed(turns) if reverse else turns:
        engine.interact(turn)
    expected = context_share(world)
    assert weights(engine, "computer-mouse where?") == pytest.approx(
        {"garden": expected, None: 1 - expected}
    )
    state = engine.memory
    histories = state.snapshots(
        {
            (t, a)
            for t in ("mouse_device", "mouse_animal")
            for a in ("location", "home_relation")
        }
    )
    assert len(histories) == 4
    for patch, support in histories.items():
        device_in_office = dict(patch)["mouse_device", "home_relation"] == "office"
        assert support.weight == pytest.approx(
            (expected if device_in_office else 1 - expected) / 2
        )


def test_overwriting_all_evidence_drops_its_context(world):
    engine = Engine(world)
    engine.interact("mouse belongs in office")
    engine.interact("mouse at garden")
    state = engine.memory
    state.publish(
        [{(s, "home_relation"): "forest" for s in ("mouse_device", "mouse_animal")}]
    )
    assert weights(engine, "computer-mouse where?") == pytest.approx(
        {"garden": 0.5, None: 0.5}
    )


def test_mixed_query_senses_preserve_their_attributes_and_priors(world):
    senses = (LexicalSense("where", 0.7), LexicalSense("color_where", 0.3))
    engine = Engine(
        replace(world, lexicon=Lexicon({**world.lexicon.entries, "lookup": senses}))
    )
    engine.interact("cup at garden")
    engine.interact("cup is red")
    result = engine.interact("cup lookup?", confidence=0)
    assert result.output == "unknown"
    assert {
        (c.attribute, c.value): c.weight for c in result.execution.candidates
    } == pytest.approx({("location", "garden"): 0.7, ("color_value", "red"): 0.3})
    scored = engine.interact("cup lookup?").execution
    assert all(r.comparisons for r in scored.readings)
    masses = {
        r.effects[0].attribute: exp(
            r.log_prior
            + sum(c.affinity * c.specificity * c.importance for c in r.comparisons)
        )
        for r in scored.readings
    }
    assert {c.attribute: c.weight for c in scored.candidates} == pytest.approx(
        {k: v / sum(masses.values()) for k, v in masses.items()}
    )
