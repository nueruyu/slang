"""Branch counts do not add evidence or pool incompatible facts."""

from math import fsum

import pytest
from slang_core.inference import (
    BoundOperation,
    Interpretation,
    PreparedInterpretation,
    execute,
)
from slang_core.memory import ConceptHeap, Memory
from slang_core.semantic import Concept


@pytest.mark.parametrize("count", [1, 3, 10])
def test_parent_count_does_not_increase_the_interpretations_mass(count):
    concepts = [Concept("field"), Concept("value"), Concept("other")]
    concepts += [
        Concept(f"owner{i}", attributes={"field": set()}) for i in range(count)
    ]
    heap = ConceptHeap({c.id: c for c in concepts})
    heap.introduce(["x"])
    state = Memory(heap)
    execute(
        state,
        (
            Interpretation.of(BoundOperation("input", "x", "field", "value")),
            Interpretation.of(BoundOperation("input", "other", "field", "value")),
        ),
    )
    assigned = fsum(
        s.weight for p, s in state.parents() if dict(p).get(("x", "field")) == "value"
    )
    assert assigned == pytest.approx(0.5)
    assert len(tuple(state.parents())) == count + 2


def test_binding_count_does_not_duplicate_a_meaning_in_operand_allocation():
    from dataclasses import replace

    from slang_core.inference import OperandRequirement
    from slang_core.semantic import Composition

    new_masses = []
    for count in (1, 3, 10):
        heap = ConceptHeap({k: Concept(k) for k in ("x", "field", "value", "seen")})
        state = Memory(heap)
        with heap.temporary():
            existing = [heap.create(Composition({"x"})) for _ in range(count)]
            heap.commit({(s, "field"): "value" for s in existing})
        requirement = OperandRequirement("op", (0, 1), "x", frozenset({"field"}))
        reading = replace(
            Interpretation.of(BoundOperation("input", "x", "field", "seen")),
            requirements=(requirement,),
        )
        execute(state, (reading,))
        # x itself is the new subject; existing instances are independent choices.
        new_masses.append(
            fsum(
                s.weight
                for p, s in state.parents()
                if dict(p).get(("x", "field")) == "seen"
            )
        )
    assert new_masses == pytest.approx([new_masses[0]] * len(new_masses))


def test_answer_count_does_not_increase_a_worlds_mass():
    from math import log

    from slang_core.inference._answers import QueryEvaluation

    heap = ConceptHeap({k: Concept(k) for k in ("x", "y", "field", "a", "b")})
    state = Memory(heap)
    reading = PreparedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    for local in [{("x", "field"): "a"}, {("x", "field"): "a", ("y", "field"): "b"}]:
        query = QueryEvaluation(state, local, 1.0)
        for _ in query.add_steps(reading, log(0.4)):
            pass
        rows = query.answers
        assert fsum(row.weight for row in rows) == pytest.approx(0.4)
        assert any(row.value == "a" for row in rows)


def test_equal_operations_do_not_merge_independent_input_interpretations():
    heap = ConceptHeap({k: Concept(k) for k in ("x", "field", "value")})
    state = Memory(heap)
    execute(
        state,
        (
            Interpretation.of(BoundOperation("input", "x", "field", "value")),
            Interpretation.of(BoundOperation("input", "x", "field", "value")),
        ),
    )
    assert len(state.branches) == 2
    assert [s.weight for _, s in state.branches] == pytest.approx([0.5, 0.5])


def test_query_interpretations_keep_separate_existing_new_allocations(monkeypatch):
    from slang_core.inference._answers import QueryEvaluation

    heap = ConceptHeap({k: Concept(k) for k in ("x", "y", "field", "a")})
    query = QueryEvaluation(Memory(heap), {("x", "field"): "a"}, 1.0)
    monkeypatch.setattr(
        query.choices,
        "contributions",
        lambda term, local, **kw: iter((("x", 1.0 if term == "x" else 0.0),)),
    )
    for subject in ("x", "y"):
        reading = PreparedInterpretation.prepare(
            Interpretation.of(BoundOperation("read", subject, "field"))
        )
        list(query.add_steps(reading, 0.0))
    # A complete match and a zero match retain their own 95:5 and 5:95 odds.
    assert [row.value for row in query.answers] == [None, "a", None, "a"]
    assert [row.weight for row in query.answers] == pytest.approx(
        [0.025, 0.475, 0.475, 0.025]
    )


@pytest.mark.parametrize("count", [1, 3, 10])
def test_same_answer_from_distinct_subjects_is_not_collapsed(monkeypatch, count):
    from slang_core.inference._answers import QueryEvaluation

    names = [f"subject{i}" for i in range(count)]
    heap = ConceptHeap({k: Concept(k) for k in ["x", "field", "a", *names]})
    query = QueryEvaluation(Memory(heap), {(name, "field"): "a" for name in names}, 1.0)
    monkeypatch.setattr(
        query.choices,
        "contributions",
        lambda *args, **kw: iter((name, 1.0) for name in names),
    )
    reading = PreparedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    list(query.add_steps(reading, 0.0))
    assert len(query.answers) == count + 1
    assert query.answers[0].value is None
    assert query.answers[0].weight == pytest.approx(0.05)
    assert [row.weight for row in query.answers[1:]] == pytest.approx(
        [0.95 / count] * count
    )
    assert fsum(row.weight for row in query.answers) == pytest.approx(1.0)


def test_equal_query_interpretations_remain_separate(monkeypatch):
    from slang_core.inference._answers import QueryEvaluation

    heap = ConceptHeap({k: Concept(k) for k in ("x", "field", "a")})
    query = QueryEvaluation(Memory(heap), {("x", "field"): "a"}, 1.0)
    monkeypatch.setattr(
        query.choices, "contributions", lambda *a, **kw: iter((("x", 1.0),))
    )
    reading = PreparedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    for _ in range(2):
        list(query.add_steps(reading, 0.0))
    assert [row.value for row in query.answers] == [None, "a", None, "a"]
    assert [row.weight for row in query.answers] == pytest.approx([0.025, 0.475] * 2)


def test_description_outcomes_share_only_their_own_readings_mass(monkeypatch):
    from slang_core.inference import _answers

    heap = ConceptHeap({k: Concept(k) for k in ("x", "y", "field", "a")})
    query = _answers.QueryEvaluation(Memory(heap), {("x", "field"): "a"}, 1.0)
    monkeypatch.setattr(
        _answers,
        "_descriptions",
        lambda read, conditions: (iter(["x"] * (3 if read.target == "x" else 1)), []),
    )
    monkeypatch.setattr(
        query.choices, "contributions", lambda *a, **kw: iter((("x", 1.0),))
    )
    for subject in ("x", "y"):
        reading = PreparedInterpretation.prepare(
            Interpretation.of(BoundOperation("read", subject, "field"))
        )
        list(query.add_steps(reading, 0.0))
    assert len(query.answers) == 8
    assert fsum(row.weight for row in query.answers[:6]) == pytest.approx(0.5)
    assert fsum(row.weight for row in query.answers[6:]) == pytest.approx(0.5)
    assert [row.weight for row in query.answers[:6]] == pytest.approx(
        [0.05 / 6, 0.95 / 6] * 3
    )
