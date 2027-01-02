import pytest
from slang_core.common import NEGATED, UNION
from slang_core.inference import BoundOperation, Interpretation, execute
from slang_core.memory import new_memory
from slang_core.semantic import Composition

RED = Composition({"cup"}).modified("color_value", "red")
BLUE = Composition({"cup"}).modified("color_value", "blue")
NOT_RED = Composition({"cup"}).modified("color_value", "red", NEGATED)


def test_ambiguous_updates_replace_stale_values_without_cross_memory_leaks(state):
    state.heap.commit({("cup", "location"): "garden"})
    independent = new_memory(state.heap.snapshot())
    readings = tuple(
        Interpretation.of(BoundOperation("input", "cup", "location", place))
        for place in ("kitchen", "office", "school")
    )
    for _ in range(3):
        previous = sum(1 for _ in state.parents())
        execute(state, readings)
        assert len(state.branches) >= 2 * previous
        answer = execute(
            state, (Interpretation.of(BoundOperation("read", "cup", "location")),)
        )
        assert answer.answer is None
    assert state.heap.local("cup", "location") == "garden"
    assert independent.heap.read("cup", "location") == "garden"
    assert not independent.branches


def test_union_is_idempotent_and_location_replacement_preserves_color(state):
    with state.heap.temporary():
        subject = state.heap.create(Composition({"cup"}))
        state.heap.commit({(subject, "location"): "garden"})
    for color in ("blue", "red", "blue"):
        execute(
            state,
            (Interpretation.of(BoundOperation(UNION, subject, "color_value", color)),),
        )
    both = frozenset({"blue", "red"})
    assert state.resolve({(subject, "color_value")}) == both
    for place in ("garden", "kitchen", "garden"):
        execute(
            state,
            (Interpretation.of(BoundOperation("input", subject, "location", place)),),
        )
        assert state.resolve({(subject, "location")}) == place
        assert state.resolve({(subject, "color_value")}) == both
    execute(
        state,
        (Interpretation.of(BoundOperation(NEGATED, subject, "color_value", "red")),),
    )
    assert {state.heap.read(subject, "color_value", p) for p, _ in state.worlds()} == {
        "blue",
        both,
    }


@pytest.mark.parametrize(
    "locations,expected",
    [
        (("garden", "kitchen"), "kitchen"),
        (("kitchen", "garden"), "garden"),
        (("garden", "kitchen", "garden"), "garden"),
    ],
)
def test_observation_order_controls_the_current_location(state, locations, expected):
    for location in locations:
        execute(
            state,
            (Interpretation.of(BoundOperation("input", "cup", "location", location)),),
        )
    result = execute(
        state, (Interpretation.of(BoundOperation("read", "cup", "location")),)
    )
    assert result.answer == expected


@pytest.mark.parametrize("distractor", ["garden", "office"])
def test_unrelated_subject_update_preserves_destination(state, distractor):
    with state.heap.temporary():
        subject = state.heap.create(Composition({"cup"}))
        other = state.heap.create(Composition({"cup"}))
        state.heap.commit(
            {(subject, "location"): "school", (other, "location"): "kitchen"}
        )
    execute(
        state,
        (Interpretation.of(BoundOperation("input", other, "location", distractor)),),
    )
    assert state.heap.read(subject, "location") == "school"
    assert state.heap.read(other, "location") == distractor
