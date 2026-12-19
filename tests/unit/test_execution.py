from dataclasses import replace

import pytest

from slang.inference import Effect, Interpretation, execute
from slang.inference.slots import Formation, Occurrence
from slang.memory import ConceptHeap, State
from slang.semantic import Concept, SemanticVector, Shape

KEY = ("item", "property")


@pytest.fixture
def state():
    vocabulary = {name: Concept(name, SemanticVector({})) for name in (*KEY, "exclude")}
    for name, value in [("initial", 0.6), ("delta", 0.2)]:
        vocabulary[name] = Concept(name, SemanticVector({"property": value}))
    state = State(ConceptHeap(vocabulary))
    state.publish([{KEY: "initial"}])
    return state


def reading(*effects):
    source = Occurrence(0, Concept("operation", SemanticVector({})))
    formation = Formation(source, (), Shape("statement"))
    return Interpretation(formation, effects, (), frozenset())


@pytest.mark.parametrize(("kind", "expected"), [("add", 0.8), ("subtract", 0.4)])
def test_arithmetic_uses_the_bound_operator(state, kind, expected):
    result = execute(state, (reading(Effect(kind, *KEY, "delta")),))
    value = state.heap.read(*KEY)
    assert result.committed == frozenset({(KEY, value)})
    assert state.heap.meaning(value).coordinates["property"] == pytest.approx(expected)
    assert state.heap.meaning("initial").coordinates["property"] == 0.6


def test_negating_a_different_value_preserves_known_value(state):
    result = execute(state, (reading(Effect("negate", *KEY, "delta", "exclude")),))
    assert not result.committed
    assert state.resolve({KEY}) == "initial"


def test_read_cannot_publish_a_modifier_or_clear_pending_changes(state):
    other = ("item", "exclude")
    state.publish([{other: "delta"}, {}])
    before = state.pending
    modifier = Effect("assign", *other, "initial")
    query = reading(Effect("read", *KEY), modifier)
    for candidates in [(query,), (query, replace(query, effects=(modifier,)))]:
        result = execute(state, candidates)
        assert result.query and result.answer is None
        assert not result.committed
        assert state.pending is before
        assert state.heap.read(*other) is None
