"""Input factors evaluate joint assignments without individual-count bonuses."""

from dataclasses import replace
from math import exp, fsum

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference._evidence import _InputEvaluation, _InputEvidence
from slang_core.inference._parents import infer_parents
from slang_core.models.memory import Memory, Parents
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Comparison, Composition, Concept, TurnProjections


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


def reading(h, axis):
    return replace(
        Interpretation.of(BoundOperation("input", "x", axis, axis + "v")),
        comparisons=Comparison.connection(
            TurnProjections(h.space),
            Composition(set(), attributes={axis: {axis + "v": 1}}),
            "x",
        ),
    )


def factors(support):
    return sorted(
        (e for e in support.evidence if isinstance(e, _InputEvidence)),
        key=lambda e: e.sequence,
    )


@pytest.mark.parametrize("cached", [False, True])
def test_five_assignments_have_independent_product_weights(cached):
    h = ConceptHeap({name: Concept(name) for name in ("x", "a", "b", "c", "v")})
    state = new_memory(h) if cached else Memory(h)
    for axis in ("a", "b", "c"):
        execute(state, (Interpretation.of(BoundOperation("input", "x", axis, "v")),))
    partitions = {}
    for patch, support in state.parents():
        local = dict(patch)
        owners = tuple(
            next(s for s in {"x", *h.instances("x")} if h.read(s, axis, local) == "v")
            for axis in ("a", "b", "c")
        )
        names = list(dict.fromkeys(owners))
        partition = tuple(names.index(s) for s in owners)
        partitions[partition] = support.weight
        assert len(factors(support)) == 3
        assert all(e.contribution == 0 for e in factors(support))
    raw = {
        (0, 0, 0): 0.95 * 0.95,
        (0, 0, 1): 0.95 * 0.05,
        (0, 1, 0): 0.05 * 0.95,
        (0, 1, 1): 0.05 * 0.95,
        (0, 1, 2): 0.05 * 0.05,
    }
    assert partitions == pytest.approx(
        {p: w / sum(raw.values()) for p, w in raw.items()}
    )


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_parent_replacement_reevaluates_each_input_once(order):
    h = heap()
    state = new_memory(h)
    for axis, confidence in zip(order, (0.25, 0.75), strict=True):
        execute(state, (reading(h, axis),), confidence=confidence)
    for patch, support in state.parents():
        local = dict(patch)
        entries = factors(support)
        assert len(entries) == 2
        assert [e.confidence for e in entries] == [0.25, 0.75]
        parent = local["x", Parents()]
        projections = TurnProjections(h.space_for(local))
        for axis, entry in zip(order, entries, strict=True):
            (comparison,) = Comparison.connection(
                projections, Composition(set(), attributes={axis: {axis + "v": 1}}), "x"
            )
            assert entry.contribution == pytest.approx(comparison.contribution)
            assert entry._parents == {(("x", Parents()), parent)}
        revised = _InputEvaluation(h).revise(support, local)
        assert revised == support
        assert revised.log_weight == support.log_weight
    # Normalized world odds equal products of the input factors, without a parent bonus.
    totals = [fsum(e.log_weight for e in factors(s)) for _, s in state.parents()]
    scale = fsum(exp(total) for total in totals)
    assert [s.weight for _, s in state.parents()] == pytest.approx(
        [exp(total) / scale for total in totals]
    )


def test_parent_candidates_do_not_score_accumulated_individuals():
    h = heap()
    rows = list(infer_parents(h, {}, {("x", "a"): "av"}))
    assert {tuple(p["x", Parents()]) for p in rows} == {("p",), ()}
    for local in rows:
        assert list(infer_parents(h, local, {("x", "a"): "av"})) == [{("x", "a"): "av"}]


def test_repeated_inputs_are_distinct_but_duplicate_observation_ids_are_not():
    h = heap()
    state = new_memory(h)
    execute(state, (reading(h, "a"),), observation_id="first")
    before = state.branches
    execute(state, (reading(h, "a"),), observation_id="first")
    assert state.branches is before
    execute(state, (reading(h, "a"),), observation_id="second")
    assert all(len(factors(s)) == 2 for _, s in state.parents())


def test_future_individuals_and_values_do_not_enter_past_comparisons():
    h = heap()
    state = new_memory(h)
    execute(state, (reading(h, "a"),))
    execute(state, (reading(h, "b"),))
    for patch, support in state.parents():
        first, second = factors(support)
        assert first._input.candidates == ((),)
        assert second._input.candidates == (("x",),)
        assert ("x", "b") not in dict(second._input.before)
        assert dict(first._input.before) == {}
        assert (
            first.log_prior <= 0
        )  # Raw lexical, operand and concept-selection factors.
        assert second.log_prior <= 0
        # The current assignment cannot retroactively add a candidate to input one.
        assert (
            _InputEvaluation(h).revise(support, dict(patch)).log_weight
            == support.log_weight
        )


def test_common_prefix_retains_inputs_when_a_parent_is_discovered_later():
    h = ConceptHeap({name: Concept(name) for name in ("a", "b", "av", "bv")})
    h.introduce(["x"])
    state = Memory(h)
    execute(state, (Interpretation.of(BoundOperation("input", "x", "a", "av")),))
    assert not state.branches
    ((_, prior),) = state.parents()
    assert len(factors(prior)) == 1
    execute(state, (Interpretation.of(BoundOperation("input", "x", "b", "bv")),))
    assert all(len(factors(s)) == 2 for _, s in state.parents())
    assert sorted(s.weight for _, s in state.parents()) == pytest.approx([0.05, 0.95])


def test_noop_write_still_records_the_input_factor():
    h = ConceptHeap({name: Concept(name) for name in ("x", "a", "v")})
    state = Memory(h)
    with h.temporary():
        subject = h.create(Composition({"x"}))
        h.commit({(subject, "a"): "v"})
    statement = Interpretation.of(
        BoundOperation(("union", "current", "input"), subject, "a", "v")
    )
    execute(state, (statement,))
    execute(state, (statement,))
    ((_, support),) = state.parents()
    assert len(factors(support)) == 2
    assert h.read(subject, "a") == "v"


def test_replay_uses_frozen_prefix_after_common_facts_are_overwritten():
    h = heap()
    h.commit({("x", "a"): "av"})
    state = Memory(h)
    r = replace(reading(h, "b"), expectations=(BoundOperation("read", "x", "a", "av"),))
    execute(state, (r,))
    (_, support) = next(iter(state.parents()))
    (entry,) = factors(support)
    expected = entry._input.evaluate(h, {("x", Parents()): frozenset({"p"})}, 1, 1)
    h.commit({("x", "a"): "bv"})
    actual = entry._input.evaluate(h, {("x", Parents()): frozenset({"p"})}, 1, 1)
    assert actual.log_weight == expected.log_weight


def test_overwritten_dynamic_value_remains_available_to_input_evaluation():
    h = heap()
    state = Memory(h)
    with h.temporary():
        value = h.create(Composition({"av"}))
        h.commit({("x", "a"): value})
    r = replace(reading(h, "b"), expectations=(BoundOperation("read", "x", "a", "av"),))
    execute(state, (r,))
    state.publish([{("x", "a"): "av"}])
    execute(state, (reading(h, "a"),))
    for patch, support in state.parents():
        assert value in factors(support)[0].references
        assert h.meaning(value)
        assert (
            _InputEvaluation(h).revise(support, dict(patch)).log_weight
            == support.log_weight
        )


def test_a_write_without_a_semantic_comparison_does_not_invent_parent_evidence():
    h = heap()
    state = Memory(h)
    execute(state, (Interpretation.of(BoundOperation("input", "x", "a", "av")),))
    assert [s.weight for _, s in state.parents()] == pytest.approx([0.5, 0.5])
    assert all(factors(s)[0].contribution == 0 for _, s in state.parents())


def test_an_axis_missing_before_parent_inference_remains_available_for_reevaluation():
    concepts = [
        Concept("axis", scale=0.5),
        Concept("field"),
        Concept("value", {"axis"}),
        Concept("owner", {"axis"}, attributes={"field": set()}),
    ]
    h = ConceptHeap({c.id: c for c in concepts})
    h.introduce(["x"])
    comparisons = Comparison.connection(
        TurnProjections(h.space), "x", "value", (("axis", 1),)
    )
    assert len(comparisons) == 1
    assert comparisons[0].contribution == 0
    state = Memory(h)
    statement = replace(
        Interpretation.of(BoundOperation("input", "x", "field", "value")),
        comparisons=comparisons,
    )
    execute(state, (statement,))
    for patch, support in state.parents():
        (entry,) = factors(support)
        local = dict(patch)
        current = Comparison.connection(
            TurnProjections(h.space_for(local)), "x", "value", (("axis", 1),)
        )
        assert entry.contribution == pytest.approx(current[0].contribution)
        if local["x", Parents()]:
            assert entry.contribution > 0
        else:
            assert entry.contribution == 0


def test_immutable_inputs_do_not_keep_dead_values_or_replay_for_an_unrelated_parent():
    h = ConceptHeap({name: Concept(name) for name in ("known", "a", "v")})
    state = Memory(h)
    with h.temporary():
        subject = h.create(Composition({"known"}))
        value = h.create(Composition({"v"}))
        h.commit({(subject, "a"): value})
    execute(state, (Interpretation.of(BoundOperation("input", subject, "a", "v")),))
    assert h.lookup(Composition({"v"})) is None
    h.introduce(["new"])
    execute(state, (Interpretation.of(BoundOperation("input", "new", "a", "v")),))
    assert all(len(factors(s)) == 2 for _, s in state.parents())
