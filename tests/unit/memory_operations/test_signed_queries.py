import pytest
from slang_core.common import NEGATED, UNION
from slang_core.inference import BoundOperation, Interpretation, execute
from slang_core.semantic import Composition

RED = Composition({"cup"}).modified("color_value", "red")
BLUE = Composition({"cup"}).modified("color_value", "blue")
NOT_RED = Composition({"cup"}).modified("color_value", "red", NEGATED)


def test_negative_query_retains_a_blue_cup_without_explicit_negation(state):
    execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "kitchen")),),
    )
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "blue")),)
    )
    before = state.branches
    result = execute(
        state, (Interpretation.of(BoundOperation("read", NOT_RED, "location", None)),)
    )
    assert state.branches is before
    assert {c.value for c in result.candidates} == {"kitchen", None}
    assert all(c.weight > 0 for c in result.candidates)
    assert not execute(
        state,
        (Interpretation.of(BoundOperation(NEGATED, "cup", "color_value", "red")),),
    ).committed
    assert (
        execute(
            state,
            (Interpretation.of(BoundOperation("read", "cup", "color_value", None)),),
        ).answer
        == "blue"
    )


def test_negative_evidence_remains_queryable_after_conflicting_input(state):
    execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "garden")),),
    )
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "blue")),)
    )

    def location_weight():
        result = execute(
            state,
            (Interpretation.of(BoundOperation("read", NOT_RED, "location", None)),),
        )
        return max(c.weight for c in result.candidates if c.value == "garden")

    unrelated = location_weight()
    execute(
        state,
        (Interpretation.of(BoundOperation(NEGATED, "cup", "color_value", "red")),),
    )
    excluded = location_weight()
    assert (
        execute(
            state,
            (Interpretation.of(BoundOperation("read", "cup", "color_value", None)),),
        ).answer
        == "blue"
    )
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "red")),)
    )
    # After the conflict, the earlier explicit exclusion still supports some
    # histories. Its weight need not fall below the pre-exclusion query.
    assert 0 < location_weight() < excluded
    assert unrelated < excluded


def test_negative_filter_keeps_branch_specific_targets(state):
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "kitchen")),)
    )
    execute(
        state, (Interpretation.of(BoundOperation("input", BLUE, "location", "garden")),)
    )
    execute(
        state,
        (Interpretation.of(BoundOperation(NEGATED, "cup", "color_value", "red")),),
    )
    result = execute(
        state, (Interpretation.of(BoundOperation("read", NOT_RED, "location", None)),)
    )
    assert {c.value for c in result.candidates} == {"kitchen", "garden", None}


def test_direct_input_supplies_the_whole_field(state):

    heap = state.heap
    execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "kitchen")),),
    )
    execute(
        state,
        (Interpretation.of(BoundOperation(NEGATED, "cup", "location", "garden")),),
    )
    removed = "location"

    def pairs():
        subjects = ("cup", *heap.instances("cup"))
        keys = {(s, k) for s in subjects for k in ("location", removed)}
        return [
            {
                s: (
                    heap.read(s, "location", dict(p)),
                    negative(heap, s, removed, dict(p)),
                )
                for s in subjects
            }
            for p in state.snapshots(keys)
        ]

    assert all(sum(r == "garden" for _, r in world.values()) == 1 for world in pairs())
    execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "garden")),),
    )
    for world in pairs():
        (removal,) = [r for v, r in world.values() if v == "garden"]
        assert removal is None
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", "cup", "location", None)),)
        ).answer
        == "garden"
    )


def test_unset_color_ranks_between_matching_and_unrelated_values(state):
    def strongest_location(result):
        return max(c.weight for c in result.candidates if c.value == "garden")

    execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "garden")),),
    )
    unset = strongest_location(
        execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        )
    )
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "blue")),)
    )
    unrelated = strongest_location(
        execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        )
    )
    before = state.branches
    result = execute(
        state, (Interpretation.of(BoundOperation("read", BLUE, "location", None)),)
    )
    assert result.answer == "garden"
    assert unrelated < unset < strongest_location(result)
    assert {c.value for c in result.candidates} == {"garden", None}
    assert sum(c.weight for c in result.candidates) == pytest.approx(1)
    assert state.branches is before


def test_conflicting_signs_leave_both_answers_open(state):
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "red")),)
    )
    execute(
        state,
        (Interpretation.of(BoundOperation(NEGATED, "cup", "color_value", "red")),),
    )
    key = ("cup", "color_value")
    assert {state.heap.read(*key, dict(p)) for p in state.snapshots({key})} == {
        None,
        "red",
    }
    assert (
        execute(
            state,
            (Interpretation.of(BoundOperation("read", "cup", "color_value", None)),),
        ).answer
        is None
    )
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "blue")),)
    )
    result = execute(
        state, (Interpretation.of(BoundOperation("read", "cup", "color_value", None)),)
    )
    assert result.answer is None
    assert {"blue", frozenset({"blue", "red"})} <= {c.value for c in result.candidates}


def negative(heap, subject, axis, local=None):
    from slang_core.memory import pack

    return pack(
        k for k, v in heap.field(subject, axis, local).coordinates.items() if v < 0
    )
