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
@pytest.mark.parametrize("known, expected", [(RED, 0.05), (BLUE, 0.725)])
def test_fresh_and_existing_paths_are_disjoint_and_count_independent(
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
    (group,) = state.branches
    assert len(group) == count + 1
    assert fsum(s.weight for s in group.values()) == pytest.approx(1)
    total = expected + count * (1 - expected)
    for patch, support in group.items():
        changes = dict(patch)
        if changes.get((new, Presence())) == new:
            assert changes[new, "link"] == "b"
            assert changes[new, "color"] == "red"
            assert support.weight == pytest.approx(expected / total)
            assert all(heap.read(s, "link", changes) == "a" for s in old)
        else:
            assert (new, "link") not in changes
            assert sum(heap.read(s, "link", changes) == "b" for s in old) == 1
            assert support.weight == pytest.approx((1 - expected) / total)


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
    } == pytest.approx(
        {(True, False): 19 / 39, (True, True): 1 / 39, (False, True): 19 / 39}
    )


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


@pytest.mark.parametrize(
    "color, reuse", [("red", 0.95), (None, 0.725), ("blue", 0.275)]
)
def test_compare_before_applying_modifier_and_keep_new_subject_independent(
    color, reuse
):
    state = memory()
    state.publish([{("item", "link"): "a", ("item", "color"): color}])
    execute(state, (write(RED, "b"),))
    (new,) = state.heap.instances("item")
    (group,) = state.branches
    for patch, support in group.items():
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
    worlds = state.snapshots({(old, "color"), (new, Presence())})
    # Three shared bits minus two competing bits, over four requested bits.
    blue_reuse = 0.05 + 0.9 * (3 - 2) / 4
    wrong_color_odds = blue_reuse / (1 - blue_reuse)
    fresh_odds = 1 / 19
    total = 2 + wrong_color_odds + fresh_odds
    assert {
        (dict(p)[old, "color"], dict(p)[new, Presence()] is not None): s.weight
        for p, s in worlds.items()
    } == pytest.approx(
        {
            ("blue", True): 1 / total,
            ("red", True): fresh_odds / total,
            ("red", False): 1 / total,
            (frozenset({"blue", "red"}), False): wrong_color_odds / total,
        }
    )


def test_explicit_negative_matches_more_strongly_than_a_different_color():
    from slang_core.semantic import TurnProjections, match_terms

    terms = TurnProjections(memory().heap.space)
    negative = RED.modified("color", "red", "remove")
    assert (
        match_terms(terms, negative, negative).contribution
        > match_terms(terms, negative, BLUE).contribution
    )


def test_negative_description_is_applied_to_existing_and_new_subjects():
    from slang_core.memory import Removals

    state = memory()
    state.publish([{("item", "color"): "red"}])
    negative = RED.modified("color", "red", "remove")
    execute(state, (write(negative, "b"),))
    (new,) = state.heap.instances("item")
    for patch in state.branches[0]:
        local = dict(patch)
        target = new if local.get((new, Presence())) == new else "item"
        assert state.heap.read(target, Removals("color"), local) == "red"
        assert state.heap.read(target, "color", local) is None


def test_removal_alone_is_visible_and_reinclusion_cancels_its_sign():
    from slang_core.memory import Removals

    state = memory()
    removed = ("item", Removals("color"))
    execute(state, (Interpretation.of(Effect("remove", "item", "color", "red")),))
    assert state.heap.read(*removed) == "red"
    execute(state, (write(RED, "a"),))
    (new,) = state.heap.instances("item")
    weights = {}
    for patch, support in state.branches[0].items():
        local = dict(patch)
        target = new if local.get((new, Presence())) == new else "item"
        weights[target] = support.weight
        assert state.heap.read(target, "color", local) == "red"
        assert state.heap.read(target, removed[1], local) is None
        if target == new:
            assert state.heap.read(*removed, local) == "red"
    assert weights == pytest.approx({"item": 0.5, new: 0.5})


def test_cleared_color_is_neither_inherited_nor_negative():
    state = memory()
    execute(state, (write(RED, "a"),))
    (old,) = state.heap.instances("item")
    state.publish([{(old, "color"): frozenset()}])
    execute(state, (write(RED, "b"),))
    weights = {
        dict(p).get((old, "link")): s.weight for p, s in state.branches[0].items()
    }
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
    (worlds,) = state.branches
    assert len(worlds) == 2
    for patch in worlds:
        local = dict(patch)
        if local.get((new, Presence())) == new:
            assert state.heap.read(new, "color", local) == {"red", "white"}
            assert state.heap.read("item", "color", local) == "blue"
        else:
            assert state.heap.read("item", "color", local) == {"blue", "red"}


def test_memory_expectation_compares_the_stored_values_current_attributes():
    from dataclasses import replace
    from math import exp

    from slang_core.semantic import TurnProjections, match_terms

    state = memory()
    state.publish([{("a", "link"): "item"}])
    state.publish([{("item", "color"): "blue"}, {("item", "color"): "red"}])
    move = replace(write("a", "b"), expectations=(Effect("read", "a", "link", RED),))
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
