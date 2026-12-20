from itertools import permutations

import pytest
from slang_core.inference import Effect, Interpretation, Observation, observe
from slang_core.memory import ConceptHeap, Memory, Presence
from slang_core.semantic import Composition, Concept


def memory():
    concepts = {
        k: Concept(k, attributes={"color": frozenset(), "link": frozenset()})
        for k in ("item", "other", "color", "link", "red", "blue", "x", "y")
    }
    return Memory(ConceptHeap(concepts))


RED = Composition({"item"}).modified("color", "red")
CREATE = Interpretation.of(Effect("assign", RED, "link", "x"))
OTHER = Interpretation.of(Effect("assign", "other", "link", "y"))


def apply(state, *readings):
    return observe(state, Observation(readings))


def test_correlated_updates_match_separate_sessions():
    shared = memory()
    apply(shared, CREATE, OTHER)
    change = Interpretation.of(Effect("include", RED, "color", "blue"))
    apply(shared, change)

    def outcomes(state):
        (subject,) = state.heap.instances("item")
        keys = [(subject, "color"), (subject, "link"), ("other", "link")]
        return {tuple(dict(p)[k] for k in keys) for p in state.snapshots(set(keys))}

    independent = set()
    for reading in (CREATE, OTHER):
        separate = memory()
        apply(separate, reading)
        apply(separate, change)
        independent.update(outcomes(separate))
    assert outcomes(shared) == independent
    assert all(colors == {"red", "blue"} for colors, _, _ in independent)


@pytest.mark.parametrize("action", ["assign", "include", "remove"])
def test_conditional_addresses_cannot_be_used_outside_their_branch(action):
    state = memory()
    apply(state, CREATE, OTHER)
    (ref,) = state.heap.instances("item")
    apply(state, Interpretation.of(Effect(action, "other", "color", ref)))
    from slang_core.memory import Removals

    key = ("other", Removals("color") if action == "remove" else "color")
    exists = (ref, Presence())
    outcomes = {(dict(p)[exists], dict(p)[key]) for p in state.snapshots({key, exists})}
    assert outcomes == {(ref, ref), (None, None)}


def test_resolved_conflicts_are_atomic_in_either_order():
    state = memory()
    apply(state, CREATE)
    (ref,) = state.heap.instances("item")
    for edits in permutations(
        (Effect("assign", RED, "link", "x"), Effect("assign", ref, "link", "y"))
    ):
        result = apply(state, Interpretation.of(*edits))
        assert result.unresolved and not result.published
        assert state.heap.read(ref, "link") == "x"


def test_non_writing_interpretation_preserves_prior_world():
    state = memory()
    apply(state, OTHER, Interpretation.of())
    key = ("other", "link")
    assert {
        dict(p)[key]: s.weight for p, s in state.snapshots({key}).items()
    } == pytest.approx({"y": 0.5, None: 0.5})
