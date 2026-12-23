from math import fsum

import pytest
from slang_core.inference import Effect, Interpretation, execute
from slang_core.memory import ConceptHeap, Presence, new_memory
from slang_core.semantic import Composition, Concept

RED = Composition({"item"}).modified("color", "red")
BLUE = Composition({"item"}).modified("color", "blue")


def memory():
    concepts = [
        Concept("root"),
        Concept("link"),
        Concept("item", {"root"}, attributes={"link": set()}, scales={"root": 0.125}),
        Concept("color"),
        Concept("red", {"color"}, scales={"color": 0.5}),
        Concept("blue", {"color"}, scales={"color": 0.5}),
        Concept("a", attributes={"link": set()}),
        Concept("b", attributes={"link": set()}),
    ]
    return new_memory(ConceptHeap({c.id: c for c in concepts}))


def write(term, value):
    return Interpretation.of(Effect("assign", term, "link", value))


@pytest.mark.parametrize("count", [1, 3, 10])
@pytest.mark.parametrize("known, expected", [(RED, 0.05), (BLUE, 0.5)])
def test_fresh_and_existing_paths_are_disjoint_and_count_independent(
    count, known, expected
):
    state = memory()
    heap = state.heap
    with heap.temporary():
        subjects = [heap.create(known) for _ in range(count)]
        heap.commit({(s, "link"): "a" for s in subjects})
    result = execute(state, (write(RED, "b"),))
    assert result.published and result.unresolved
    *old, new = heap.instances("item")
    assert old == subjects
    (group,) = state.branches
    assert len(group) == count + 1
    assert fsum(s.weight for s in group.values()) == pytest.approx(1)
    for patch, support in group.items():
        changes = dict(patch)
        if changes.get((new, Presence())) == new:
            assert changes[new, "link"] == "b"
            assert changes[new, "color"] == "red"
            assert support.weight == pytest.approx(expected)
            assert all(heap.read(s, "link", changes) == "a" for s in old)
        else:
            assert (new, "link") not in changes
            assert sum(heap.read(s, "link", changes) == "b" for s in old) == 1
            assert support.weight == pytest.approx((1 - expected) / count)


def test_absent_candidate_does_not_take_weight_from_another_branch():
    state = memory()
    execute(state, (write(RED, "a"), Interpretation.of()))
    (first,) = state.heap.instances("item")
    execute(state, (write(RED, "b"),))
    _, second = state.heap.instances("item")
    snapshots = state.snapshots({(s, Presence()) for s in (first, second)})
    assert {
        tuple(
            dict(p)[s, Presence()] is not None for s in (first, second)
        ): support.weight
        for p, support in snapshots.items()
    } == pytest.approx({(True, False): 0.475, (True, True): 0.025, (False, True): 0.5})


def test_same_subject_is_chosen_once_for_multiple_effects():
    state = memory()
    execute(state, (write(RED, "a"),))
    (old,) = state.heap.instances("item")
    statement = Interpretation.of(
        Effect("assign", RED, "link", "b"), Effect("include", RED, "color", "blue")
    )
    execute(state, (statement,))
    _, new = state.heap.instances("item")
    (group,) = state.branches
    assert len(group) == 2
    for patch, support in group.items():
        updated = {s for (s, _), _ in patch}
        assert updated in ({old}, {new})
        assert support.weight == pytest.approx(0.05 if new in updated else 0.95)


def test_temporary_duplicate_does_not_replace_or_remove_published_address():
    state = memory()
    execute(state, (write(RED, "a"),))
    heap = state.heap
    first = heap.lookup(RED)
    with heap.temporary():
        second = heap.create(RED)
        assert second != first
        assert heap.lookup(RED) == first
    assert heap.instances("item") == (first,)
    assert heap.lookup(RED) == first
