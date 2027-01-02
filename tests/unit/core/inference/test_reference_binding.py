from math import fsum

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.common import NEGATED, UNION
from slang_core.models.memory import Presence
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Composition, Concept

RED = Composition({"item"}).modified("color", "red")
BLUE = Composition({"item"}).modified("color", "blue")


def memory():
    concepts = [
        Concept("root", scale=0.125),
        Concept("link"),
        Concept("item", {"root"}, attributes={"link": set()}),
        Concept("color", scale=0.5),
        Concept("red", {"color"}),
        Concept("blue", {"color"}),
        Concept("a", attributes={"link": set()}),
        Concept("b", attributes={"link": set()}),
    ]
    return new_memory(ConceptHeap({c.id: c for c in concepts}))


def write(term, value):
    return Interpretation.of(BoundOperation("input", term, "link", value))


@pytest.mark.parametrize("count", [1, 3, 10])
@pytest.mark.parametrize("known, expected", [(RED, 0.05), (BLUE, 0.5)])
def test_distinct_subjects_keep_their_raw_odds_before_world_normalization(
    count, known, expected
):
    state = memory()
    heap = state.heap
    with heap.temporary():
        subjects = [heap.create(known) for _ in range(count)]
        heap.commit(
            {(s, "link"): "a" for s in subjects}
            | {(s, axis): v for s in subjects for axis, v in known.properties}
        )
    result = execute(state, (write(RED, "b"),))
    assert result.published and result.unresolved
    *old, new = heap.instances("item")
    assert old == subjects
    group = state.branches
    assert len(group) == count + 1
    assert fsum(s.weight for _, s in group) == pytest.approx(1)
    for patch, support in group:
        changes = dict(patch)
        if changes.get((new, Presence())) == new:
            assert changes[new, "link"] == "b"
            assert changes[new, "color"] == "red"
            assert support.weight == pytest.approx(
                expected / (expected + count * (1 - expected))
            )
            assert all(heap.read(s, "link", changes) == "a" for s in old)
        else:
            assert (new, "link") not in changes
            assert sum(heap.read(s, "link", changes) == "b" for s in old) == 1
            assert support.weight == pytest.approx(
                (1 - expected) / (expected + count * (1 - expected))
            )


def test_absent_candidate_does_not_take_weight_from_another_branch():
    state = memory()
    execute(state, (write(RED, "a"), Interpretation.of()))
    (first,) = state.heap.instances("item")
    execute(state, (write(RED, "b"),))
    _, second = state.heap.instances("item")
    snapshots = state.weighted_snapshots({(s, Presence()) for s in (first, second)})
    assert {
        tuple(
            dict(p)[s, Presence()] is not None for s in (first, second)
        ): support.weight
        for p, support in snapshots
    } == pytest.approx(
        {(True, False): 0.5 * 0.95, (True, True): 0.5 * 0.05, (False, True): 0.5}
    )


def test_same_subject_is_chosen_once_for_multiple_effects():
    state = memory()
    execute(state, (write(RED, "a"),))
    (old,) = state.heap.instances("item")
    statement = Interpretation.of(
        BoundOperation("input", RED, "link", "b"),
        BoundOperation(UNION, RED, "color", "blue"),
    )
    execute(state, (statement,))
    _, new = state.heap.instances("item")
    group = state.branches
    assert len(group) == 2
    for patch, support in group:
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


@pytest.mark.parametrize(
    "color, reuse", [("red", 0.95), (None, 0.05 + 0.9 * 0.5 * 3 / 4), ("blue", 0.5)]
)
def test_compare_before_applying_modifier_and_keep_new_subject_independent(
    color, reuse
):
    state = memory()
    state.publish([{("item", "link"): "a", ("item", "color"): color}])
    execute(state, (write(RED, "b"),))
    (new,) = state.heap.instances("item")
    group = state.branches
    for patch, support in group:
        local = dict(patch)
        if local.get((new, Presence())) == new:
            assert support.weight == pytest.approx(1 - reuse)
            assert state.heap.read(new, "color", local) == "red"
            assert state.heap.read("item", "color", local) == color
        else:
            assert support.weight == pytest.approx(reuse)
            assert state.heap.read("item", "link", local) == "b"
            expected = {"blue", "red"} if color == "blue" else "red"
            assert state.heap.read("item", "color", local) == expected


def test_compare_each_branch_after_replacing_the_original_color():
    state = memory()
    execute(state, (write(RED, "a"),))
    (old,) = state.heap.instances("item")
    state.publish([{(old, "color"): "blue"}, {(old, "color"): "red"}])
    execute(state, (write(RED, "b"),))
    _, new = state.heap.instances("item")
    worlds = state.weighted_snapshots({(old, "color"), (new, Presence())})
    # Three shared bits and one orthogonal color bit. Both colors are known.
    blue_reuse = 0.05 + 0.9 * 2**-1
    assert {
        (dict(p)[old, "color"], dict(p)[new, Presence()] is not None): s.weight
        for p, s in worlds
    } == pytest.approx(
        {
            ("blue", True): 0.5 * (1 - blue_reuse),
            ("red", True): 0.5 * 0.05,
            ("red", False): 0.5 * 0.95,
            (frozenset({"blue", "red"}), False): 0.5 * blue_reuse,
        }
    )


def test_explicit_negative_matches_more_strongly_than_a_different_color():
    from slang_core.models.semantic import TurnProjections, match_terms

    terms = TurnProjections(memory().heap.space)
    negative = Composition({"item"}).modified("color", "red", NEGATED)
    assert (
        match_terms(terms, negative, negative).contribution
        > match_terms(terms, negative, BLUE).contribution
    )


def test_negative_description_is_applied_to_existing_and_new_subjects():

    state = memory()
    state.publish([{("item", "color"): "red"}])
    negative = Composition({"item"}).modified("color", "red", NEGATED)
    execute(state, (write(negative, "b"),))
    (new,) = state.heap.instances("item")
    assert _signs(state, new) == {
        (new, None, "red"),
        ("item", "red", None),
        ("item", None, "red"),
    }


def _signs(state, new):

    for_target = set()
    for local, _ in state.worlds():
        target = new if local.get((new, Presence())) == new else "item"
        for_target.add(
            (
                target,
                state.heap.read(target, "color", local),
                negative(state.heap, target, "color", local),
            )
        )
    return for_target


def test_positive_input_does_not_erase_the_negative_path():

    state = memory()
    removed = ("item", "color")
    execute(
        state, (Interpretation.of(BoundOperation(NEGATED, "item", "color", "red")),)
    )
    assert negative(state.heap, *removed) == "red"
    execute(state, (write(RED, "a"),))
    (new,) = state.heap.instances("item")
    assert _signs(state, new) == {
        (new, "red", None),
        ("item", "red", None),
        ("item", None, "red"),
    }
    for local, _ in state.worlds():
        if local.get((new, Presence())) == new:
            assert negative(state.heap, *removed, local) == "red"


def test_cleared_color_is_neither_inherited_nor_negative():
    state = memory()
    execute(state, (write(RED, "a"),))
    (old,) = state.heap.instances("item")
    state.publish([{(old, "color"): frozenset()}])
    execute(state, (write(RED, "b"),))
    weights = {dict(p).get((old, "link")): s.weight for p, s in state.branches}
    assert weights["b"] == pytest.approx(0.725)


def test_fresh_subject_inherits_static_definition_but_no_sibling_edits():
    concepts = [
        Concept("color"),
        Concept("red"),
        Concept("blue"),
        Concept("white"),
        Concept("item", attributes={"color": {"white"}, "link": set()}),
        Concept("link"),
        Concept("a", attributes={"link": set()}),
    ]
    state = new_memory(ConceptHeap({c.id: c for c in concepts}))
    state.publish([{("item", "color"): "blue"}])
    execute(state, (write(RED, "a"),))
    (new,) = state.heap.instances("item")
    worlds = state.branches
    assert len(worlds) == 2
    for patch, _ in worlds:
        local = dict(patch)
        if local.get((new, Presence())) == new:
            assert state.heap.read(new, "color", local) == {"red", "white"}
            assert state.heap.read("item", "color", local) == "blue"
        else:
            assert state.heap.read("item", "color", local) == {"blue", "red"}


def test_memory_expectation_compares_the_stored_values_current_attributes():
    from dataclasses import replace
    from math import exp

    from slang_core.models.semantic import TurnProjections, match_terms

    state = memory()
    state.publish([{("a", "link"): "item"}])
    state.publish([{("item", "color"): "blue"}, {("item", "color"): "red"}])
    move = replace(
        write("a", "b"), expectations=(BoundOperation("read", "a", "link", RED),)
    )
    execute(state, (move,))
    scores = {
        local["item", "color"]: score
        for local, score in state.worlds()
        if state.heap.read("a", "link", local) == "b"
    }
    terms = TurnProjections(state.heap.space)
    delta = (
        match_terms(terms, RED, RED).contribution
        - match_terms(terms, RED, BLUE).contribution
    )
    assert 0 < delta < 1
    assert exp(scores["red"] - scores["blue"]) == pytest.approx(exp(delta))


def negative(heap, subject, axis, local=None):
    from slang_core.models.memory import pack

    return pack(
        k for k, v in heap.field(subject, axis, local).coordinates.items() if v < 0
    )
