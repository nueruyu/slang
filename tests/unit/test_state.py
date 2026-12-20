from itertools import product

import pytest

from slang.memory import ConceptHeap, State
from slang.semantic import Concept, SemanticVector

A, B = ("a", "key"), ("b", "key")


@pytest.fixture
def state():
    return State(
        ConceptHeap(
            {x: Concept(x, SemanticVector({})) for x in ("a", "b", "key", "x", "y")}
        )
    )


def test_resolution_matches_explicit_histories(state):
    groups = [
        [{A: "x"}, {B: "x"}],
        [{B: "x"}],
        [{A: None}, {}],
        [{A: "y", B: None}, {B: "y", A: None}],
        [{A: None}, {B: None}],
        [{A: "x"}, {A: "y"}],
        [{A: "x", B: "x"}],
    ]
    for end, options in enumerate(groups, 1):
        state.publish(options)
        for keys in ({A}, {B}, {A, B}):
            answers = set()
            for history in product(*groups[:end]):
                world = {}
                for patch in history:
                    world.update(patch)
                values = {world.get(key) for key in keys} - {None}
                answers.add(values.pop() if len(values) == 1 else None)
            expected = answers.pop() if len(answers) == 1 else None
            assert state.resolve(keys) == expected, (end, keys)


def test_pending_reference_is_live_until_superseded(state):
    with state.heap.temporary():
        value = state.heap.allocate(SemanticVector({}))
        state.publish([{A: value}, {}])
    assert state.heap.meaning(value).coordinates == {}
    state.publish([{A: "x"}])
    assert not state.pending
    with pytest.raises(KeyError):
        state.heap.meaning(value)


def test_ambiguous_replacement_reports_removal(state):
    state.publish([{A: "x", B: "x"}])
    assert state.publish([{A: "y"}, {A: "x"}]) == frozenset({(A, None)})
    assert state.heap.read(*B) == "x"
    assert state.resolve({A}) is None


def test_partial_overwrite_merges_support_without_losing_the_empty_branch(state):
    from slang.memory import Evidence

    weak = Evidence(0.2, (0.1,))
    strong = Evidence(0.8, (0.9,))
    state.publish(
        [{A: "x", B: "x"}, {A: "y", B: "x"}, {}], evidence=[weak, strong, weak]
    )
    state.publish([{A: "x"}])
    (group,) = state.pending
    assert group == {frozenset({(B, "x")}): {weak, strong}, frozenset(): {weak}}
    assert state.resolve({B}) is None


def test_a_clear_masks_a_known_value_only_in_its_own_branch(state):
    state.publish([{A: "x", B: "x"}])
    state.publish([{A: None}, {B: None}])
    assert state.resolve({A, B}) == "x"
    assert state.resolve({A}) is None
    state.publish([{A: None}, {}])
    assert state.resolve({A, B}) is None
