"""Parent evaluation updates evidence instead of recounting earlier attributes."""

import pytest
from slang_core.inference._parents import infer_parents
from slang_core.memory import ConceptHeap, Parents, Presence
from slang_core.semantic import Concept


def heap():
    concepts = [
        Concept("root", scale=0.5),
        Concept("a", {"root"}, scale=0.5),
        Concept("b", {"root"}, scale=0.125),
        Concept("av", {"a"}),
        Concept("bv", {"b"}),
        Concept("p", attributes={"a": set(), "b": set()}),
        Concept("b_only", attributes={"b": set()}),
    ]
    result = ConceptHeap({c.id: c for c in concepts})
    result.introduce(["x"])
    return result


def choose(h, before, patch, parent, confidence=1):
    return next(
        (p, g)
        for p, g in infer_parents(h, before, patch, confidence)
        if p["x", Parents()] == frozenset({parent})
    )


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_fixed_individual_and_parent_have_order_independent_total(order):
    h = heap()
    local = {}
    total = 0
    for axis in order:
        patch, gain = choose(h, local, {("x", axis): axis + "v"}, "p")
        local.update(patch)
        total += gain
    # Owning a and b supplies 2 bits; values supply another 1 + 3 bits.
    assert total == pytest.approx(2 / 6)
    assert list(infer_parents(h, local, {("x", order[-1]): order[-1] + "v"}, 1)) == [
        ({("x", order[-1]): order[-1] + "v"}, 0)
    ]


def test_parent_replacement_removes_the_previous_parent_evaluation():
    h = heap()
    first, old_gain = choose(h, {}, {("x", "b"): "bv"}, "b_only")
    updated, gain = choose(h, first, {("x", "a"): "av"}, "p")
    assert old_gain == 0.25
    assert old_gain + gain == pytest.approx(1 / 3)
    assert updated["x", Parents()] == {"p"}


def test_previous_individuals_are_evaluated_when_another_individual_changes():
    h = heap()
    first, old_gain = choose(h, {}, {("x", "a"): "av"}, "p")
    with h.temporary():
        second = h.create(h.origin("x"))
        h.commit({}, roots={second})
    h.conditional.add(second)
    patch = {(second, Presence()): second, (second, "b"): "bv"}
    _, gain = choose(h, first, patch, "p")
    _, partial_gain = choose(h, first, patch, "b_only")
    # p explains the old a example (.5) and new b example (.25).
    # b_only explains only b (.25); the old individual cannot disappear from scope.
    assert old_gain + gain == pytest.approx(0.75)
    assert old_gain + partial_gain == pytest.approx(0.25)
    assert ("x", "b") not in patch


def test_value_change_updates_support_without_creating_new_parent_forks():
    h = heap()
    first, _ = choose(h, {}, {("x", "a"): "av"}, "p")
    choices = list(infer_parents(h, first, {("x", "a"): frozenset()}, 1))
    assert len(choices) == 1
    patch, gain = choices[0]
    assert patch["x", Parents()] == {"p"}
    assert gain == pytest.approx(-0.5)


@pytest.mark.parametrize("confidence", [0, 0.25, 1])
def test_input_confidence_scales_only_the_evaluation_change(confidence):
    h = heap()
    first, _ = choose(h, {}, {("x", "a"): "av"}, "p")
    _, gain = choose(h, first, {("x", "b"): "bv"}, "p", confidence)
    assert gain == pytest.approx(confidence * (1 / 3 - 0.5))
