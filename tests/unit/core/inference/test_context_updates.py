"""Evidence integration with explicit interpretations, independent of parsing."""

from dataclasses import replace

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Comparison, Concept, TurnProjections


@pytest.fixture
def state():
    concepts = [
        Concept("home_relation"),
        Concept("location"),
        Concept("typical_context"),
        Concept("context", scale=0.5),
        Concept("natural", {"context"}),
        Concept("sports", {"context"}),
        Concept(
            "bat_animal",
            attributes={"home_relation": set(), "typical_context": {"natural"}},
        ),
        Concept(
            "bat_equipment",
            attributes={"home_relation": set(), "typical_context": {"sports"}},
        ),
        Concept("cave", attributes={"typical_context": {"natural"}}),
        Concept("stadium", attributes={"typical_context": {"sports"}}),
    ]
    return new_memory(ConceptHeap({c.id: c for c in concepts}))


def readings(state, place, subjects=("bat_animal", "bat_equipment")):
    projections = TurnProjections(state.heap.space)
    return tuple(
        replace(
            Interpretation.of(BoundOperation("input", subject, "home_relation", place)),
            comparisons=(
                Comparison.compare(projections, subject, place, "typical_context"),
            ),
        )
        for subject in subjects
    )


@pytest.mark.parametrize("first", ["cave", "stadium"])
def test_relation_comparison_works_in_either_order(first, state):
    second = "cave" if first == "stadium" else "stadium"
    for place in (first, second):
        result = execute(state, readings(state, place))
        assert result.unresolved and not result.committed
        options = state.branches
        seen = set()
        for patch, path in options:
            (target,) = [
                s for (s, axis), v in patch if axis == "home_relation" and v == place
            ]
            (subject,) = state.heap.origin(target).labels
            seen.add(subject)
            # A reading can bind to a remembered subject with another label.
            assert any(
                {s for s, _ in e.gains} == {target}
                and e.affinities
                == tuple(c.affinity for c in dict.fromkeys(r.comparisons))
                and any(
                    c.axis == "typical_context"
                    and c.left == r.operations[0].target
                    and c.right == place
                    for c in r.comparisons
                )
                for r in result.readings
                for e in path.evidence
            )
        assert seen == {"bat_animal", "bat_equipment"}
    result = execute(
        state,
        (Interpretation.of(BoundOperation("read", "bat_equipment", "home_relation")),),
    )
    assert {c.value for c in result.candidates} == {first, second, None}
    assert state.heap.read("bat_animal", "home_relation") is None
    execute(state, readings(state, "stadium", ("bat_equipment",)))
    assert (
        execute(
            state,
            (
                Interpretation.of(
                    BoundOperation("read", "bat_equipment", "home_relation")
                ),
            ),
        ).answer
        == "stadium"
    )
    assert state.heap.read("bat_equipment", "location") is None


def test_replay_and_queries_preserve_each_world_and_its_evidence(state):
    first = readings(state, "cave")
    execute(state, first, confidence=0.5, observation_id="first")
    before = state.branches
    assert execute(state, first, observation_id="first").duplicate
    assert state.branches is before
    execute(state, readings(state, "stadium"), confidence=0.5)
    before = state.branches
    query = (
        Interpretation.of(BoundOperation("read", "bat_equipment", "home_relation")),
    )
    result = execute(state, query)
    assert {c.value for c in result.candidates} == {"cave", "stadium", None}
    assert sum(c.weight for c in result.candidates) == pytest.approx(1)
    assert execute(state, query).candidates == result.candidates
    assert state.branches is before
