import pytest
from slang_core.models.common import NEGATED, UNION
from slang_core.models.semantic import Composition

RED = Composition({"cup"}).modified("color_value", "red")
BLUE = Composition({"cup"}).modified("color_value", "blue")
NOT_RED = Composition({"cup"}).modified("color_value", "red", NEGATED)


def test_negative_query_retains_a_blue_cup_without_explicit_negation(state, apply):
    apply("input", "cup", "location", "kitchen")
    apply(UNION, "cup", "color_value", "blue")
    before = state.branches
    result = apply("read", NOT_RED, "location")
    assert state.branches is before
    assert {c.value for c in result.candidates} == {"kitchen", None}
    assert all(c.weight > 0 for c in result.candidates)
    assert not apply(NEGATED, "cup", "color_value", "red").committed
    assert apply("read", "cup", "color_value").answer == "blue"


def test_negative_evidence_remains_queryable_after_conflicting_input(apply):
    apply("input", "cup", "location", "garden")
    apply(UNION, "cup", "color_value", "blue")

    def location_weight():
        result = apply("read", NOT_RED, "location")
        return max(c.weight for c in result.candidates if c.value == "garden")

    unrelated = location_weight()
    apply(NEGATED, "cup", "color_value", "red")
    excluded = location_weight()
    assert apply("read", "cup", "color_value").answer == "blue"
    apply(UNION, "cup", "color_value", "red")
    # After the conflict, the earlier explicit exclusion still supports some
    # histories. Its weight need not fall below the pre-exclusion query.
    assert 0 < location_weight() < excluded
    assert unrelated < excluded


def test_negative_filter_keeps_branch_specific_targets(apply):
    apply("input", RED, "location", "kitchen")
    apply("input", BLUE, "location", "garden")
    apply(NEGATED, "cup", "color_value", "red")
    result = apply("read", NOT_RED, "location")
    assert {c.value for c in result.candidates} == {"kitchen", "garden", None}


def test_direct_input_supplies_the_whole_field(state, apply):
    heap = state.heap
    apply("input", "cup", "location", "kitchen")
    apply(NEGATED, "cup", "location", "garden")

    def pairs():
        subjects = ("cup", *heap.instances("cup"))
        keys = {(s, "location") for s in subjects}
        return [
            {
                s: (
                    heap.read(s, "location", dict(p)),
                    negative(heap, s, "location", dict(p)),
                )
                for s in subjects
            }
            for p in state.snapshots(keys)
        ]

    assert all(sum(r == "garden" for _, r in world.values()) == 1 for world in pairs())
    apply("input", "cup", "location", "garden")
    for world in pairs():
        (removal,) = [r for v, r in world.values() if v == "garden"]
        assert removal is None
    assert apply("read", "cup", "location").answer == "garden"


def test_unset_color_ranks_between_matching_and_unrelated_values(state, apply):
    def strongest_location(result):
        return max(c.weight for c in result.candidates if c.value == "garden")

    apply("input", "cup", "location", "garden")
    unset = strongest_location(apply("read", RED, "location"))
    apply(UNION, "cup", "color_value", "blue")
    unrelated = strongest_location(apply("read", RED, "location"))
    before = state.branches
    result = apply("read", BLUE, "location")
    assert result.answer == "garden"
    assert unrelated < unset < strongest_location(result)
    assert {c.value for c in result.candidates} == {"garden", None}
    assert sum(c.weight for c in result.candidates) == pytest.approx(1)
    assert state.branches is before


def test_conflicting_signs_leave_both_answers_open(state, apply):
    apply(UNION, "cup", "color_value", "red")
    apply(NEGATED, "cup", "color_value", "red")
    key = ("cup", "color_value")
    assert {state.heap.read(*key, dict(p)) for p in state.snapshots({key})} == {
        None,
        "red",
    }
    assert apply("read", "cup", "color_value").answer is None
    apply(UNION, "cup", "color_value", "blue")
    result = apply("read", "cup", "color_value")
    assert result.answer is None
    assert {"blue", frozenset({"blue", "red"})} <= {c.value for c in result.candidates}


def negative(heap, subject, axis, local=None):
    from slang_core.models.memory import pack

    return pack(
        k for k, v in heap.field(subject, axis, local).coordinates.items() if v < 0
    )
