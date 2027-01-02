from math import log

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.memory import Support
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Composition, Concept


def bound(state, *labels):
    """World selection given a known address, independent of referent search."""
    with state.heap.temporary():
        addresses = tuple(state.heap.create(Composition({label})) for label in labels)
        state.heap.commit({}, roots=addresses)
    return addresses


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
    key = (bound(state, "item")[0], "axis")
    state.publish_branches(
        (frozenset({(key, value)}), Support(log(weight)))
        for value, weight in zip(("a", "b", None), weights, strict=True)
        if weight
    )
    before = state.branches
    result = execute(state, (Interpretation.of(BoundOperation("read", *key)),))
    assert result.answer == expected
    assert state.branches is before
    assert {c.value: c.weight for c in result.candidates} == pytest.approx(
        {
            v: w / sum(weights)
            for v, w in zip(("a", "b", None), weights, strict=True)
            if w
        }
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_equal_answers_do_not_outvote_the_strongest_world(indexed):
    from slang_core.models.memory import Memory

    heap = ConceptHeap(
        {k: Concept(k) for k in ("item", "axis", "other", "a", "b", "c")}
    )
    state = new_memory(heap) if indexed else Memory(heap)
    first, second = bound(state, "item", "other")
    state.publish_branches(
        (
            frozenset({((first, "axis"), value), ((second, "axis"), other)}),
            Support(log(weight)),
        )
        for value, other, weight in [
            ("a", "a", 0.30),
            ("a", "b", 0.25),
            ("b", "c", 0.45),
        ]
    )
    for subject, expected in [(first, "b"), (second, "c")]:
        result = execute(
            state, (Interpretation.of(BoundOperation("read", subject, "axis")),)
        )
        assert result.answer == expected
        assert [c.weight for c in result.candidates] == pytest.approx(
            [0.45, 0.30, 0.25]
        )


def test_factored_and_explicit_worlds_produce_the_same_candidates():
    keys = ("item", "axis", "other", "a", "b")

    def memory():
        return new_memory(ConceptHeap({key: Concept(key) for key in keys}))

    factored, explicit = memory(), memory()
    item, other = (bound(factored, "item")[0], "axis"), ("other", "axis")
    assert bound(explicit, "item")[0] == item[0]
    left = [("a", 0.6), ("b", 0.4)]
    right = [("a", 0.7), ("b", 0.3)]
    for key, options in [(item, left), (other, right)]:
        factored.publish_branches(
            (frozenset({(key, value)}), Support(log(w))) for value, w in options
        )
    explicit.publish_branches(
        (frozenset({(item, a), (other, b)}), Support(log(x * y)))
        for a, x in left
        for b, y in right
    )
    for state in (explicit, factored):
        question = Interpretation.of(BoundOperation("read", *item))
        result = execute(state, (question,))
        assert result.answer == "a"
        assert [c.value for c in result.candidates] == ["a", "b", "a", "b"]
        assert [c.weight for c in result.candidates] == pytest.approx(
            [0.42, 0.28, 0.18, 0.12]
        )


def test_merged_storage_keeps_competing_worlds_separate_after_overwrite():
    state = new_memory(
        ConceptHeap({k: Concept(k) for k in ("item", "other", "axis", "a", "b")})
    )
    item, other = (bound(state, "item")[0], "axis"), ("other", "axis")
    state.publish_branches(
        (frozenset({(item, a), (other, b)}), Support(log(w)))
        for a, b, w in [("a", "a", 0.3), ("a", "b", 0.25), ("b", "a", 0.45)]
    )
    state.publish([{other: "b"}])
    result = execute(state, (Interpretation.of(BoundOperation("read", *item)),))
    assert result.answer == "b"
    assert [c.weight for c in result.candidates] == pytest.approx([0.45, 0.30, 0.25])
