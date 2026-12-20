import pytest

from slang import Engine, load_knowledge
from slang.inference import Effect
from slang.semantic import Composition


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


@pytest.mark.parametrize(
    "text",
    [
        "cup move to dog",
        "garden move to kitchen",
        "cup move to garden to kitchen",
        "cup move from garden from kitchen",
    ],
)
def test_complete_but_unsupported_operations(engine, text):
    readings = engine.interpret(text)
    assert readings and not any(r.score for r in readings)


def test_read_only_composition_preserves_both_scopes(engine):
    readings = engine.interpret("red cup at kitchen")
    assert len(readings) == 2
    (viable,) = (r for r in readings if r.viable)
    subject = Composition(frozenset({"cup"})).modified("color_value", "red")
    assert viable.effects == (Effect("assign", subject, "location", "kitchen"),)
    assert any(r.conflicts for r in readings)
    assert engine.memory.state(engine.knowledge).heap.read("cup", "location") is None


@pytest.mark.parametrize("phrase", ["from garden to kitchen", "to kitchen from garden"])
def test_role_binding_is_independent_of_word_order(engine, phrase):
    (reading,) = engine.interpret(f"dog moves cup {phrase}")
    assert reading.score > 0
    assert reading.effects == (Effect("assign", "cup", "location", "kitchen"),)


def test_copula_and_redirection_do_not_write_operator_tokens(engine):
    for text, axis in [
        ("fish is at river", "location"),
        ("fish belongs in river", "home_relation"),
    ]:
        readings = [r for r in engine.interpret(text) if r.score]
        assert readings
        assert all(
            r.effects == (Effect("assign", "fish", axis, "river"),) for r in readings
        )


def test_explicit_predicate_checks_its_source_before_shared_target_binding(engine):
    (reading,) = [r for r in engine.interpret("ball color blue") if r.score]
    assert reading.effects == (Effect("assign", "ball_sphere", "color_value", "blue"),)


def test_negation_records_exclusion_without_turning_the_operator_into_a_value():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.interact("cup is red")
    engine.interact("cup is not red")
    heap = engine.memory.state(engine.knowledge).heap
    negative = heap.read("cup", "color_value")
    assert heap.read(negative, "negated_value") == "red"
    assert engine.interact("cup what-color?").output == "unknown"
    engine.interact("cup is blue")
    assert engine.interact("cup what-color?").output == "blue"
    with pytest.raises(KeyError):
        heap.meaning(negative)


def test_consensus_is_committed_without_crossing_alternatives():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    result = engine.interact("red cup at bank")
    state = engine.memory.state(engine.knowledge)
    assert result.execution.unresolved
    (subject,) = state.heap.instances("cup")
    assert state.heap.read(subject, "color_value") == "red"
    assert state.heap.read(subject, "location") is None
    assert state.heap.read("cup", "color_value") is None
    assert state.heap.read("cup", "location") is None
    assert len(state.pending[0]) == 2
    assert engine.interact("cup where?").output == "unknown"
    engine.interact("cup at garden")
    assert not state.pending
    assert engine.interact("cup where?").output == "garden"


def test_a_question_cannot_execute_its_modifiers():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.interact("cup is blue")
    engine.interact("red cup where?")
    assert engine.interact("cup what-color?").output == "blue"


def test_arithmetic_creates_a_fresh_value_without_mutating_other_references():
    from dataclasses import replace

    from slang.semantic import (
        Binding,
        Concept,
        Operation,
        SemanticSpace,
        SemanticVector,
    )

    base = load_knowledge("datasets/spatial-world")
    concepts = dict(base.concepts)
    concepts["red"] = Concept("red", SemanticVector({"color_value": 0.3}))
    concepts["blue"] = Concept("blue", SemanticVector({"color_value": 0.5}))
    bindings = dict(base.bindings)
    bindings["blue"] = Binding(
        bindings["blue"].shape, Operation("add", 0, "color_value")
    )
    knowledge = replace(
        base,
        bindings=bindings,
        space=SemanticSpace(
            tuple(concepts.values()), shapes=tuple(base.space.shapes.values())
        ),
    )
    engine = Engine(knowledge)
    engine.interact("cup is red")
    engine.interact("dog is red")
    engine.interact("cup is blue")
    heap = engine.memory.state(knowledge).heap
    assert heap.meaning(heap.read("cup", "color_value")).coordinates == {
        "color_value": 0.8
    }
    assert heap.read("dog", "color_value") == "red"
    assert heap.meaning("red").coordinates == {"color_value": 0.3}


@pytest.mark.parametrize("first", ["cave", "stadium"])
def test_relation_comparison_works_in_either_order(first):
    engine = Engine(load_knowledge("datasets/spatial-world"))
    second = "cave" if first == "stadium" else "stadium"
    for place in (first, second):
        assert engine.interact(f"bat belongs in {place}").output is None
    assert engine.interact("baseball-bat home?").output == "stadium"
    state = engine.memory.state(engine.knowledge)
    assert state.heap.read("bat_animal", "home_relation") == "cave"
    assert state.heap.read("bat_equipment", "location") is None


def test_an_ambiguous_update_hides_stale_answers_without_leaking_to_another_dialogue():
    knowledge = load_knowledge("datasets/spatial-world")
    engine = Engine(knowledge)
    engine.interact("cup at garden")
    assert Engine(knowledge).interact("cup where?").output == "unknown"
    for _ in range(3):
        engine.interact("cup at bank")
        assert engine.interact("cup where?").output == "unknown"
    assert len(engine.memory.state(knowledge).pending) == 1


def test_operator_does_not_contribute_its_own_meaning(engine):
    (reading,) = engine.interpret("cup is red")
    assert reading.effects == (Effect("include", "cup", "color_value", "red"),)
    assert engine.knowledge.concepts["is"].vector.coordinates == {}
