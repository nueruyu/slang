from math import log

import pytest
from slang_core.inference import Effect, Interpretation, execute
from slang_core.memory import ConceptHeap, Support, new_memory
from slang_core.semantic import Concept


@pytest.mark.parametrize(
    "weights, expected",
    [
        ((0.95, 0, 0.05), "a"),
        ((0.4, 0.35, 0.25), "a"),
        ((0.1, 0.2, 0.7), None),
        ((0.5, 0.5, 0), None),
        ((0.5, 0, 0.5), None),
        ((0.3, 0.1 + 0.2, 0.4), None),
        ((0.1 + 0.2, 0.3, 0.2), None),
    ],
)
def test_unique_leader_including_unanswered_mass_preserves_histories(weights, expected):
    state = new_memory(ConceptHeap({k: Concept(k) for k in ("item", "axis", "a", "b")}))
    key = ("item", "axis")
    state.publish_branches(
        (frozenset({(key, value)}), Support(log(weight)))
        for value, weight in zip(("a", "b", None), weights, strict=True)
        if weight
    )
    before = state.branches
    result = execute(state, (Interpretation.of(Effect("read", *key)),))
    assert result.answer == expected
    assert state.branches is before
    assert {c.value: c.weight for c in result.candidates} == pytest.approx(
        {
            v: w / sum(weights)
            for v, w in zip(("a", "b", None), weights, strict=True)
            if w
        }
    )
