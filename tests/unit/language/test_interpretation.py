from dataclasses import replace
from math import log2

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import interpret
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import SemanticSpace, SemanticVector
from slang_language import Engine, load_knowledge


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def modified_space(engine, changes):
    concepts = dict(engine.knowledge.concepts)
    for key, coordinates in changes.items():
        concept = concepts[key]
        # This fixture exercises graded parent links in isolation.
        concepts[key] = replace(
            concept,
            attributes={},
            labels=SemanticVector({**concept.parent_links.coordinates, **coordinates}),
        )
    return SemanticSpace(tuple(concepts.values()))


@pytest.mark.parametrize("strength", [0, 0.25, 1e-170, 1])
def test_label_membership_does_not_gate_a_bound_slot(engine, strength, declared):
    space = modified_space(
        engine, {"cup": {"spatial": strength}, "dog": {"spatial": strength}}
    )
    (formation,) = declared(engine.compose("dog moves cup to kitchen"))
    reading = interpret(formation, space)
    assert reading.viable
    assert reading.operations == (
        BoundOperation("input", "cup", "location", "kitchen"),
    )
    state = new_memory(ConceptHeap(space.concepts))
    execute(state, (reading,))
    assert state.resolve({("cup", "location")}) == "kitchen"


def test_pending_support_stays_with_the_compared_subject(engine, declared):
    space = modified_space(
        engine,
        {
            "crane_bird": {"context_aquatic": 1, "context_industrial": 0},
            "crane_machine": {"context_aquatic": 0, "context_industrial": 1},
            "harbor": {
                "context_aquatic": 0.01,
                "context_industrial": 1,
                "location": 0.5,
                "spatial": 0.5,
            },
        },
    )
    readings = tuple(
        interpret(f, space)
        for f in declared(engine.compose("crane belongs in harbor"))
        if f.complete
    )
    state = new_memory(ConceptHeap(space.concepts))
    result = execute(state, readings)
    assert result.unresolved
    group = state.branches
    # Both readings share the context axis. Harbor activates each category differently.
    base, category = -log2(0.2 * 0.05), -log2(0.5)
    expected = {"crane_bird": 0.01, "crane_machine": 1}
    assert len(group) == len(expected)
    for reading in readings:
        (comparison,) = (c for c in reading.comparisons if c.axis == "typical_context")
        assert (comparison.right, comparison.axis) == ("harbor", "typical_context")
        affinity = 2 ** -(
            base + category - max(base, (base + category) * expected[comparison.left])
        )
        assert comparison.affinity == pytest.approx(affinity)
        patch = frozenset({((comparison.left, "home_relation"), "harbor")})
        (support,) = dict(group)[patch].evidence
        assert support.affinities == pytest.approx(
            tuple(c.affinity for c in dict.fromkeys(reading.comparisons))
        )


def test_conflicting_roles_still_prevent_execution(engine, declared):
    readings = declared(engine.interpret("cup move to garden to kitchen"))
    assert readings and all(
        "destination" in r.conflicts and not r.viable for r in readings
    )


@pytest.mark.parametrize("text", ["dog move", "dog move from garden"])
def test_missing_destination_effect_is_declared_by_the_slot(text, declared):
    engine = Engine(load_knowledge("datasets/spatial-world"))
    (reading,) = declared(engine.interpret(text))
    assert reading.operations == (BoundOperation("input", "dog", "location", None),)
    bindings = dict(engine.knowledge.bindings)
    movement = bindings["move"]
    bindings["move"] = replace(
        movement,
        declared_slots=(
            replace(movement.slots[0], effect=movement.operations[0]),
            replace(movement.slots[1], effect=None),
        ),
    )
    strict = Engine(replace(engine.knowledge, bindings=bindings))
    (reading,) = declared(strict.interpret(text))
    assert reading.operations == ()
