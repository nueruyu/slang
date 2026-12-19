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
            vector=SemanticVector({**concept.vector.coordinates, **coordinates}),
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
