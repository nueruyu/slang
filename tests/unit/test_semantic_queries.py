from math import exp

import pytest
from slang_core.inference import Effect, Interpretation, execute
from slang_core.memory import ConceptHeap, new_memory
from slang_core.semantic import Composition, Concept


def memory():
    concepts = [
        Concept("root"),
        Concept(
            "container",
            {"root"},
            attributes={"location": set()},
            scales={"root": 0.125},
        ),
        Concept("cup", {"container"}, scales={"container": 0.5}),
        Concept("color"),
        Concept("red", {"color"}, scales={"color": 0.25}),
        Concept("blue", {"color"}, scales={"color": 0.25}),
        Concept("location", attributes={"location": set()}),
        Concept("garden", {"location"}, scales={"location": 0.5}),
        Concept("room", {"location"}, scales={"location": 0.5}),
        Concept("owner"),
    ]
    return new_memory(ConceptHeap({c.id: c for c in concepts}))


def ask(state, subject):
    before = state.branches
    result = execute(state, (Interpretation.of(Effect("read", subject, "location")),))
    assert state.branches is before
    assert not result.published
    return result


@pytest.mark.parametrize(
    "color,answer", [(None, "garden"), ("red", "garden"), ("blue", None)]
)
def test_query_reuses_write_odds_without_allocating_or_requiring_a_modifier(
    color, answer
):
    state = memory()
    attrs = {("cup", "location"): "garden"}
    if color:
        attrs["cup", "color"] = color
    state.publish([attrs])
    term = Composition({"cup"}).modified("color", "red")
    result = ask(state, term)
    assert result.answer == answer
    assert state.heap.instances("cup") == ()
    expected = {c.value: c.weight for c in result.candidates}
    assert set(expected) == {"garden", None}
    execute(state, (Interpretation.of(Effect("assign", term, "location", "room")),))
    actual = {
        state.heap.read("cup", "location", local): exp(weight)
        for local, weight in state.worlds()
    }
    assert actual["room"] == pytest.approx(expected["garden"])
    assert actual["garden"] == pytest.approx(expected[None])


def test_ancestor_request_competes_with_no_match_using_the_same_fit():
    state = memory()
    assert ask(state, "container").answer is None
    state.publish([{("cup", "location"): "garden"}])
    result = ask(state, "container")
    # Container and cup carry 3 and 4 bits along the same path.
    assert result.answer == "garden"
    assert result.candidates[0].weight == pytest.approx(0.05 + 0.9 * 3 / 4)
    assert result.candidates[1].value is None


def test_partial_and_conflicting_candidates_keep_distinct_weights_in_one_world():
    state = memory()
    with state.heap.temporary():
        second = state.heap.create(Composition({"cup"}))
        state.heap.commit(
            {
                ("cup", "location"): "garden",
                (second, "color"): "blue",
                (second, "location"): "room",
            }
        )
    result = ask(state, Composition({"cup"}).modified("color", "red"))
    scores = {c.value: c.weight for c in result.candidates}
    assert scores["garden"] > scores["room"] > 0
    assert scores[None] > 0
    assert sum(scores.values()) == pytest.approx(1)


def test_cached_comparisons_respect_child_changes_and_match_full_scan():
    from slang_core.memory import BranchList, Memory

    def scores(indexed):
        state = memory()
        if not indexed:
            state = Memory(state.heap, BranchList())
        heap = state.heap
        with heap.temporary():
            child = heap.create(Composition({"cup"}))
            heap.commit({("cup", "location"): "garden", ("cup", "container"): child})
        state.publish([{(child, "color"): "red"}, {(child, "color"): "blue"}])
        request = Composition({"cup"}).modified(
            "container", Composition({"cup"}).modified("color", "red")
        )
        return ask(state, request).candidates

    assert scores(True) == scores(False)


@pytest.mark.parametrize(
    "extra", [{}, {("cup", "color"): "red"}, {("cup", "owner"): "room"}]
)
def test_reference_ignores_unrequested_fields_but_retains_subject_resolution(extra):
    state = memory()
    state.publish([{("cup", "location"): "garden", **extra}])
    assert ask(state, "cup").candidates[0].weight == pytest.approx(0.95)
    assert ask(state, "container").candidates[0].weight == pytest.approx(0.725)
