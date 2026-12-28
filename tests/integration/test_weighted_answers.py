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
            scales = {p: concepts[key].scales[p] for p in labels - {axis}}
            scales[axis] = 0.05
            concepts[key] = replace(
                concepts[key], labels=labels, scales=scales, attributes={}
            )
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
    result = engine.interact("mouse home?")
    assert result.output == "office"
    assert [c.value for c in result.execution.candidates] == ["office", "office"]
    assert [c.weight for c in result.execution.candidates] == pytest.approx(
        [expected, 1 - expected]
    )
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
    assert answers["red"] == answers["blue"]
    assert answers[both] / answers["red"] == pytest.approx(reuse / (1 - reuse))
    assert sum(answers.values()) == pytest.approx(1)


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
    result = engine.interact("cup where?")
    assert [c.value for c in result.execution.candidates] == [
        "kitchen",
        "garden",
        "kitchen",
    ]
    assert [c.weight for c in result.execution.candidates] == pytest.approx(
        [0.5, 0.3, 0.2]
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

    # The two interpretations with no reuse preserve both independent scores.
    pairs = {}
    for local, score in state.worlds():
        pair = tuple(
            local.get((s, "home_relation")) for s in ("mouse_device", "mouse_animal")
        )
        if None not in pair:
            pairs[pair] = score
    assert pairs["office", "forest"] - pairs["forest", "office"] == pytest.approx(
        context_score(world, "mouse_device", "office")
        - context_score(world, "mouse_animal", "office")
        + context_score(world, "mouse_animal", "forest")
        - context_score(world, "mouse_device", "forest")
    )
    engine.interact("mouse at garden")
    check_worlds(engine, "computer-mouse where?", "location")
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


def check_worlds(engine, question, axis):
    """Read a single unambiguous vocabulary sense directly in each world."""
    state = engine.memory
    subjects = ("mouse_device", *state.heap.instances("mouse_device"))
    expected = []
    for local, score in state.worlds():
        values = {state.heap.read(s, axis, local) for s in subjects} - {None}
        assert len(values) <= 1
        expected.append((next(iter(values), None), exp(score)))
    before = state.branches
    result = engine.interact(question).execution
    assert state.branches is before
    actual = [(c.value, c.weight) for c in result.candidates]
    assert {v for v, _ in actual} == {v for v, _ in expected}
    for value in {v for v, _ in expected}:
        assert sorted(w for v, w in actual if v == value) == pytest.approx(
            sorted(w for v, w in expected if v == value)
        )
    return result


def test_aliases_and_replays_preserve_each_world_without_rescoring(world):
    knowledge = replace(
        world,
        lexicon=Lexicon(
            {**world.lexicon.entries, "alias": world.lexicon.entries["mouse"]}
        ),
    )
    engine = Engine(knowledge)
    engine.interact("mouse belongs in office", confidence=0.5, observation_id="a")
    resumed = Engine(knowledge, engine.memory)
    assert resumed.interact(
        "alias belongs in office", observation_id="a"
    ).execution.duplicate
    resumed.interact("alias at garden")
    check_worlds(resumed, "computer-mouse where?", "location")
    resumed.interact("alias belongs in office", confidence=0.5)
    resumed.interact("mouse is white")
    check_worlds(resumed, "computer-mouse what-color?", "color_value")


def test_new_question_cannot_replay_previous_comparisons(world):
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
    before = state.branches
    for _ in range(2):
        result = engine.interact("mouse where?")
        assert result.output == "unknown"
        for place in ("garden", "forest"):
            assert sorted(
                c.weight for c in result.execution.candidates if c.value == place
            ) == pytest.approx(sorted(exp(weight) / 2 for _, weight in state.worlds()))
        assert state.branches is before


def test_prior_is_not_relearned_from_a_neutral_turn(world):
    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = Engine(knowledge)
    engine.interact("mouse belongs in office")
    engine.interact("mouse at kitchen")
    engine.interact("mouse is white")
    result = check_worlds(engine, "computer-mouse what-color?", "color_value")
    assert result.answer is None
    strongest = {}
    for candidate in result.candidates:
        strongest.setdefault(candidate.value, candidate.weight)
    assert strongest["white"] / strongest[None] == pytest.approx(0.2 / 0.8)


@pytest.mark.parametrize("reverse", [False, True])
def test_context_is_scored_once_in_either_order(world, reverse):
    engine = Engine(world)
    turns = ["mouse belongs in office", "mouse at garden"]
    for turn in reversed(turns) if reverse else turns:
        engine.interact(turn)
    result = check_worlds(engine, "computer-mouse where?", "location")
    assert len(result.candidates) == 6
    first, second = result.candidates[:2]
    assert {first.value, second.value} == {"garden", None}
    assert first.weight == pytest.approx(second.weight)
    assert result.answer is None
    # Compare the independent device/animal assignments with no reuse.
    independent = {}
    for local, score in engine.memory.worlds():
        for a, b in [
            ("mouse_device", "mouse_animal"),
            ("mouse_animal", "mouse_device"),
        ]:
            if (
                local.get((a, "home_relation")) == "office"
                and local.get((b, "location")) == "garden"
            ):
                independent[a] = score
    expected = context_share(world)
    assert exp(
        independent["mouse_device"] - independent["mouse_animal"]
    ) == pytest.approx(expected / (1 - expected))


def test_overwrite_cannot_replay_or_combine_previous_evidence(world):
    engine = Engine(world)
    engine.interact("mouse belongs in office")
    engine.interact("mouse at garden")
    state = engine.memory
    before = check_worlds(engine, "computer-mouse where?", "location")
    state.publish(
        [{(s, "home_relation"): "forest" for s in ("mouse_device", "mouse_animal")}]
    )
    after = check_worlds(engine, "computer-mouse where?", "location")
    assert [c.weight for c in after.candidates] == pytest.approx(
        [c.weight for c in before.candidates]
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

    def check_axes(execution, expected):
        for axis, value in [("location", "garden"), ("color_value", "red")]:
            candidates = [c for c in execution.candidates if c.attribute == axis]
            assert {c.value for c in candidates} == {value}
            assert sorted(c.weight for c in candidates) == pytest.approx(
                sorted(exp(w) * expected[axis] for _, w in engine.memory.worlds())
            )

    check_axes(result.execution, {"location": 0.7, "color_value": 0.3})
    scored = engine.interact("cup lookup?").execution
    assert all(r.comparisons for r in scored.readings)
    masses = {
        r.effects[0].attribute: exp(
            r.log_prior
            + sum(c.affinity * c.specificity * c.importance for c in r.comparisons)
        )
        for r in scored.readings
    }
    check_axes(scored, {k: v / sum(masses.values()) for k, v in masses.items()})
