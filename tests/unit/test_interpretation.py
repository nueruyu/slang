from dataclasses import replace

import pytest

from slang import Engine, load_knowledge
from slang.inference import Effect, execute, interpret
from slang.memory import ConceptHeap, State
from slang.semantic import SemanticSpace, SemanticVector


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def modified_space(engine, changes):
    concepts = dict(engine.knowledge.concepts)
    for key, coordinates in changes.items():
        concept = concepts[key]
        concepts[key] = replace(
            concept,
            labels=SemanticVector({**concept.vector.coordinates, **coordinates}),
        )
    return SemanticSpace(tuple(concepts.values()))


def test_fractional_requirements_reach_the_correct_slots(engine):
    space = modified_space(engine, {"cup": {"movable": 0.25}, "dog": {"movable": 0.8}})
    (formation,) = engine.compose("dog moves cup to kitchen")
    reading = interpret(formation, space)
    assert reading.effects == (Effect("assign", "cup", "location", "kitchen"),)
    assert {(r.concept, r.axis): r.observations for r in reading.requirements} == {
        ("dog", "movable"): ((0, 0.8),),
        ("cup", "movable"): ((0, 0.25),),
        ("kitchen", "location"): ((0, 1), (1, 1)),
    }
    assert reading.score == pytest.approx(0.2)


def test_pending_support_stays_with_the_compared_subject(engine):
    space = modified_space(
        engine, {"harbor": {"context_aquatic": 0.01, "location": 0.5, "outdoor": 0.5}}
    )
    readings = tuple(
        interpret(f, space)
        for f in engine.compose("crane belongs in harbor")
        if f.complete
    )
    state = State(ConceptHeap(space.concepts))
    result = execute(state, readings)
    assert result.unresolved
    (group,) = state.pending
    water = space.weights["context_aquatic"]
    industrial = space.weights["context_industrial"]
    harbor_mass = 0.01 * water + industrial
    expected = {
        "crane_bird": 0.02 * water / (water + harbor_mass),
        "crane_machine": 2 * industrial / (industrial + harbor_mass),
    }
    assert len(group) == len(expected)
    for reading in readings:
        (comparison,) = reading.comparisons
        assert (comparison.right, comparison.axis) == ("harbor", "typical_context")
        affinity = expected[comparison.left]
        assert comparison.affinity == pytest.approx(affinity)
        patch = frozenset({((comparison.left, "home_relation"), "harbor")})
        (support,) = group[patch]
        assert support.score == pytest.approx(0.5)
        assert support.affinities == pytest.approx((affinity,))


@pytest.mark.parametrize(
    "text", ["cup belongs in garden", "red cup at garden", "red red cup at garden"]
)
def test_repeated_requirements_keep_the_trace_without_multiplying_the_same_fact(
    engine, text
):
    # Declare repeated requirements in this fixture, independently of
    # which properties happen to have a subject constraint in the world.
    bindings = dict(engine.knowledge.bindings)
    modifier = bindings["red"]
    bindings["red"] = replace(
        modifier,
        operation=replace(modifier.operation, requires=((0, "physical_object"),)),
    )
    engine = Engine(replace(engine.knowledge, bindings=bindings))
    space = modified_space(engine, {"cup": {"physical_object": 0.5, "artifact": 0}})
    readings = [interpret(f, space) for f in engine.compose(text) if f.complete]
    assert readings
    for r in readings:
        assert (
            sum(
                q.concept == "cup" and q.axis == "physical_object"
                for q in r.requirements
            )
            >= 2
        )
        if r.conflicts:
            assert not r.viable and r.score == 0
        else:
            assert r.score == pytest.approx(0.5)
    assert any(r.viable for r in readings)


def test_requirement_selects_source_independently_of_operation_kind(engine):
    (formation,) = engine.compose("cup color red")
    op = formation.source.binding.operation
    assert op.requires_source == ((1, "color_value"),)
    assert interpret(formation, engine.knowledge.space).score > 0
    use_head = replace(op, requires=op.requires_source, requires_source=())
    binding = replace(formation.source.binding, operation=use_head)
    changed = replace(formation, source=replace(formation.source, binding=binding))
    assert interpret(changed, engine.knowledge.space).score == 0


def test_positive_support_survives_floating_point_underflow(engine):
    space = modified_space(
        engine, {"cup": {"movable": 1e-170}, "dog": {"movable": 1e-170}}
    )
    (formation,) = engine.compose("dog moves cup to kitchen")
    reading = interpret(formation, space)
    assert reading.score == 0 and reading.viable
    state = State(ConceptHeap(space.concepts))
    execute(state, (reading,))
    assert state.resolve({("cup", "location")}) == "kitchen"
