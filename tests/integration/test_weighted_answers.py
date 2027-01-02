from dataclasses import replace
from math import exp, log

import pytest
from slang_core.models.semantic import (
    Comparison,
    Composition,
    SemanticSpace,
    TurnProjections,
    match_terms,
)
from slang_language import load_knowledge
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
        for key in (left, right):
            concepts[key] = replace(
                concepts[key], attributes={"typical_context": {axis}}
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
    # Retain the strongest world for each answer, never the last duplicate.
    best = {}
    for c in result.execution.candidates:
        best.setdefault(c.value, c.weight)
    return best


@pytest.mark.parametrize("confidence", [0, 0.5, 1])
def test_measured_evidence_and_unanswered_mass_are_preserved(
    world, confidence, declared_engine
):
    engine = declared_engine(world)
    result = engine.interact("mouse belongs in office", confidence=confidence)
    assert result.execution.unresolved
    expected = context_share(world, confidence=confidence)
    assert dict(engine.memory.branches)[
        frozenset({(("mouse_device", "home_relation"), "office")})
    ].weight == pytest.approx(expected)
    check_worlds(engine, "computer-mouse home?", "home_relation")
    result = engine.interact("mouse home?")
    assert {c.value for c in result.execution.candidates} == {"office", None}
    assert all(c.weight > 0 for c in result.execution.candidates)
    assert sum(c.weight for c in result.execution.candidates) == pytest.approx(1)
    assert not engine.memory.heap.has_facts("mouse_device")


def test_prior_is_counted_once_for_a_shared_subject(world, declared_engine):
    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = declared_engine(knowledge)
    result = engine.interact("mouse belongs in office")
    assert sorted(
        r.formation.log_prior for r in result.execution.readings
    ) == pytest.approx([log(0.2), log(0.8)])
    expected = context_share(world, prior=0.2)
    assert dict(engine.memory.branches)[
        frozenset({(("mouse_device", "home_relation"), "office")})
    ].weight == pytest.approx(expected)
    check_worlds(engine, "computer-mouse home?", "home_relation")


def test_replay_is_idempotent_across_dialogue_engines(world, declared_engine):
    engine = declared_engine(world)
    engine.interact("mouse belongs in office", observation_id="first")
    state = engine.memory
    before = state.branches
    resumed = declared_engine(world, engine.memory)
    duplicate = resumed.interact("mouse belongs in office", observation_id="first")
    assert duplicate.execution.duplicate
    assert state.branches is before
    assert (
        not declared_engine(world)
        .interact("mouse belongs in office", observation_id="first")
        .execution.duplicate
    )


def test_a_simultaneous_set_is_one_answer(world, declared_engine):
    engine = declared_engine(world)
    engine.interact("cup is blue")
    engine.interact("cup is red")
    both = frozenset({"red", "blue"})
    answers = weights(engine, "cup what-color?")
    assert set(answers) == {both, "red", "blue", None}
    state = engine.memory
    key = ("cup", "color_value")
    reuse = sum(
        s.weight for p, s in state.weighted_snapshots({key}) if dict(p)[key] == both
    )
    assert 0 < reuse < 1
    assert answers["red"] == answers["blue"]
    assert answers[both] / answers["red"] == pytest.approx(reuse / (1 - reuse))
    assert sum(
        c.weight for c in engine.interact("cup what-color?").execution.candidates
    ) == pytest.approx(1)


def test_question_priors_distribute_mass_among_supported_answers(
    world, declared_engine
):
    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = declared_engine(knowledge)
    state = engine.memory
    state.publish(
        [
            {
                ("mouse_device", "location"): "office",
                ("mouse_animal", "location"): "garden",
            }
        ]
    )
    candidates = engine.interact("mouse where?").execution.candidates
    answers = {}
    for candidate in candidates:
        answers.setdefault(candidate.value, candidate.weight)
    assert answers["garden"] > answers["office"] > 0
    assert answers[None] > 0
    # Equal returned values retain separate interpretations and subject choices.
    assert len(candidates) > len(answers)
    assert sum(candidate.weight for candidate in candidates) == pytest.approx(1)


@pytest.mark.parametrize("confidence", [-1, 1.5, float("inf"), float("nan")])
def test_invalid_confidence_cannot_change_memory(world, confidence, declared_engine):
    engine = declared_engine(world)
    with pytest.raises(ValueError, match="confidence"):
        engine.interact("mouse belongs in office", confidence=confidence)
    assert not engine.memory.branches


def test_equal_answers_from_distinct_paths_keep_individual_weights(
    world, declared_engine
):
    from slang_core.models.memory import Support

    engine = declared_engine(world)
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
    known = [c for c in result.execution.candidates if c.value is not None]
    assert [c.value for c in known] == ["kitchen", "garden", "kitchen"]
    assert [c.weight / known[0].weight for c in known] == pytest.approx(
        [1, 0.3 / 0.5, 0.2 / 0.5]
    )
    assert len(result.execution.candidates) == 6
    check_worlds(
        engine,
        "red cup where?",
        "location",
        Composition({"cup"}).modified("color_value", "red"),
    )


@pytest.mark.parametrize(
    "place,favored", [("office", "mouse_device"), ("forest", "mouse_animal")]
)
def test_independent_contexts_in_separate_dialogues(
    world, place, favored, declared_engine
):
    engine = declared_engine(world)
    engine.interact(f"mouse belongs in {place}")
    group = engine.memory.branches
    axis = "context_office" if place == "office" else "context_woodland"
    assert dict(group)[
        frozenset({((favored, "home_relation"), place)})
    ].weight == pytest.approx(context_share(world, axis))


def test_opposing_evidence_keeps_both_context_strengths_and_subjects(
    world, declared_engine
):
    engine = declared_engine(world)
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


def check_worlds(engine, question, axis, request="mouse_device"):
    """Enumerate the fixture's worlds independently, using raw odds before normalization."""
    state = engine.memory
    heap = state.heap
    projections = TurnProjections(heap.space)
    expected = []
    for local, score in state.worlds():
        subjects = heap.stored_subjects() | {s for s, _ in local}
        matches = []
        for s in subjects:
            from slang_core.models.memory import Presence

            if s in heap.conditional and local.get((s, Presence())) != s:
                continue
            if not heap.has_facts(s, local):
                continue
            term = Composition(heap.labels(s)) if isinstance(s, int) else s
            fit = match_terms(
                projections,
                request,
                term,
                candidate_attributes=heap.observed_attributes(s, local),
            )
            value = heap.read(s, axis, local)
            matches.append((value, max(0, fit.contribution)))
        if not matches:
            expected.append((None, exp(score)))
            continue
        best = max(score for _, score in matches)
        # One factor per remembered subject, including equal returned values.
        # Normalize once across all worlds, not once within each world.
        raw = [(value, 0.05 + 0.9 * fit) for value, fit in matches]
        raw.append((None, 0.05 + 0.9 * (1 - best)))
        expected.extend((value, exp(score) * factor) for value, factor in raw)
    total = sum(w for _, w in expected)
    before = state.branches
    from slang_core.inference import SearchBudget

    task = engine.evaluate(question)
    completed = task.run(SearchBudget(max_steps=20000))
    assert completed.relation_complete and completed.meaning_complete
    result = task.finish(SearchBudget(max_steps=0))
    assert state.branches is before
    actual = [(c.value, c.weight) for c in result.candidates]
    assert {v for v, _ in actual} == {v for v, _ in expected}
    for value in {v for v, _ in expected}:
        assert sorted(w for v, w in actual if v == value) == pytest.approx(
            sorted(w / total for v, w in expected if v == value)
        )
    return result


def test_aliases_preserve_operations_and_replay_ids(world, declared):
    from slang_language import Engine

    knowledge = replace(
        world,
        lexicon=Lexicon(
            {**world.lexicon.entries, "alias": world.lexicon.entries["mouse"]}
        ),
    )
    engine = Engine(knowledge)
    original = declared(engine.interpret("mouse belongs in office"))
    alias = declared(engine.interpret("alias belongs in office"))
    assert original and alias
    assert {(r.operations, r.comparisons, r.log_prior) for r in alias} == {
        (r.operations, r.comparisons, r.log_prior) for r in original
    }
    engine.interact("mouse belongs in office", confidence=0.5, observation_id="a")
    before = engine.memory.branches
    resumed = Engine(knowledge, engine.memory)
    assert resumed.interact(
        "alias belongs in office", observation_id="a"
    ).execution.duplicate
    assert resumed.memory.branches is before


def test_new_question_cannot_replay_previous_comparisons(world, declared_engine):
    engine = declared_engine(world)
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
    first = engine.interact("mouse where?").execution
    second = engine.interact("mouse where?").execution
    assert first.candidates == second.candidates
    assert {c.value for c in first.candidates} == {"garden", "forest", None}
    assert state.branches is before


def test_prior_is_not_relearned_from_a_neutral_turn(world, declared):
    from slang_language import Engine

    senses = (LexicalSense("mouse_device", 0.2), LexicalSense("mouse_animal", 0.8))
    knowledge = replace(
        world, lexicon=Lexicon({**world.lexicon.entries, "mouse": senses})
    )
    engine = Engine(knowledge)
    # Exercise the ordinary language path: recognition can introduce meanings,
    # but an observation must not rewrite the weights of existing lexical entries.
    engine.interact("mouse is white")
    readings = declared(engine.interpret("mouse what-color?"))
    expected = {"mouse_device": 0.2, "mouse_animal": 0.8}
    assert {r.operations[0].target for r in readings} == set(expected)
    for reading in readings:
        assert exp(reading.log_prior) == pytest.approx(
            expected[reading.operations[0].target]
        )
    assert knowledge.lexicon.entries["mouse"] == senses


@pytest.mark.parametrize("reverse", [False, True])
def test_context_is_scored_once_in_either_order(world, reverse, declared_engine):
    engine = declared_engine(world)
    turns = ["mouse belongs in office", "mouse at garden"]
    for turn in reversed(turns) if reverse else turns:
        engine.interact(turn)
    result = check_worlds(engine, "computer-mouse where?", "location")
    assert {c.value for c in result.candidates} == {"garden", None}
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


def test_overwrite_cannot_replay_or_combine_previous_evidence(world, declared_engine):
    engine = declared_engine(world)
    engine.interact("mouse belongs in office")
    engine.interact("mouse at garden")
    state = engine.memory
    check_worlds(engine, "computer-mouse where?", "location")
    before = sorted(w for _, w in state.worlds())
    state.publish(
        [{(s, "home_relation"): "forest" for s in ("mouse_device", "mouse_animal")}]
    )
    check_worlds(engine, "computer-mouse where?", "location")
    assert sorted(w for _, w in state.worlds()) == pytest.approx(before)


def test_mixed_query_senses_preserve_their_attributes_and_priors(
    world, declared_engine
):
    senses = (LexicalSense("where", 0.7), LexicalSense("color_where", 0.3))
    engine = declared_engine(
        replace(world, lexicon=Lexicon({**world.lexicon.entries, "lookup": senses}))
    )
    engine.interact("cup at garden")
    engine.interact("cup is red")
    result = engine.interact("cup lookup?", confidence=0)
    assert result.output == "unknown"

    def check_axes(execution, expected):
        for axis, value in [("location", "garden"), ("color_value", "red")]:
            candidates = [c for c in execution.candidates if c.attribute == axis]
            assert {c.value for c in candidates} == {value, None}
            assert sum(c.weight for c in candidates) == pytest.approx(expected[axis])

    check_axes(result.execution, {"location": 0.7, "color_value": 0.3})
    scored = engine.interact("cup lookup?").execution
    assert all(not r.comparisons for r in scored.readings)
    masses = {
        r.operations[0].attribute: exp(
            r.log_prior
            + sum(c.affinity * c.specificity * c.importance for c in r.comparisons)
        )
        for r in scored.readings
    }
    check_axes(scored, {k: v / sum(masses.values()) for k, v in masses.items()})
