from dataclasses import replace

import pytest
from slang_core.inference import Effect, execute, interpret
from slang_core.memory import ConceptHeap, new_memory
from slang_core.semantic import SemanticSpace, SemanticVector
from slang_language import Engine, load_knowledge


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def modified_space(engine, changes):
    concepts = dict(engine.knowledge.concepts)
    for key, coordinates in changes.items():
        concept = concepts[key]
        concepts[key] = replace(
            concept,
            scales={p: v for p, v in concept.scales.items() if coordinates.get(p, 1)},
            labels=SemanticVector({**concept.parent_links.coordinates, **coordinates}),
        )
    return SemanticSpace(tuple(concepts.values()))


@pytest.mark.parametrize("strength", [0, 0.25, 1e-170, 1])
def test_label_membership_does_not_gate_a_bound_slot(engine, strength):
    space = modified_space(
        engine, {"cup": {"movable": strength}, "dog": {"movable": strength}}
    )
    (formation,) = engine.compose("dog moves cup to kitchen")
    reading = interpret(formation, space)
    assert reading.viable
    assert reading.effects == (Effect("assign", "cup", "location", "kitchen"),)
    state = new_memory(ConceptHeap(space.concepts))
    execute(state, (reading,))
    assert state.resolve({("cup", "location")}) == "kitchen"


def test_pending_support_stays_with_the_compared_subject(engine):
    space = modified_space(
        engine,
        {
            "crane_bird": {"context_aquatic": 1, "context_industrial": 0},
            "crane_machine": {"context_aquatic": 0, "context_industrial": 1},
            "harbor": {
                "context_aquatic": 0.01,
                "context_industrial": 1,
                "location": 0.5,
                "outdoor": 0.5,
            },
        },
    )
    readings = tuple(
        interpret(f, space)
        for f in engine.compose("crane belongs in harbor")
        if f.complete
    )
    state = new_memory(ConceptHeap(space.concepts))
    result = execute(state, readings)
    assert result.unresolved
    (group,) = state.branches
    # The industrial feature supplies full evidence for the common
    # ancestor, which competes with the 1% direct aquatic match.
    aquatic = space.weights["context_aquatic"]
    inherited = (space.weights["typical_context"] / aquatic) ** 2
    expected = {
        "crane_bird": (max(0.01, inherited), aquatic),
        "crane_machine": (1, space.weights["context_industrial"]),
    }
    assert len(group) == len(expected)
    for reading in readings:
        (comparison,) = (c for c in reading.comparisons if c.axis == "typical_context")
        assert (comparison.right, comparison.axis) == ("harbor", "typical_context")
        affinity, specificity = expected[comparison.left]
        assert comparison.specificity == pytest.approx(specificity)
        assert comparison.affinity == pytest.approx(affinity)
        patch = frozenset({((comparison.left, "home_relation"), "harbor")})
        (support,) = group[patch].evidence
        assert support.affinities == pytest.approx(
            tuple(c.affinity for c in dict.fromkeys(reading.comparisons))
        )


def test_conflicting_roles_still_prevent_execution(engine):
    readings = engine.interpret("cup move to garden to kitchen")
    assert readings and all(
        "destination" in r.conflicts and not r.viable for r in readings
    )
