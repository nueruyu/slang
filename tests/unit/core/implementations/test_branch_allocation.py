"""Branch counts do not add evidence or pool incompatible facts."""

import pytest
from slang_core import execute
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.memory import Memory
from slang_core.models.possibility import EvaluatedInterpretation, Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Concept


@pytest.mark.parametrize("count", [1, 3, 10])
def test_parent_count_does_not_reduce_each_worlds_relative_weight(count):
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
    worlds = tuple(state.parents())
    assert len(worlds) == count + 2
    assert [s.weight for _, s in worlds] == pytest.approx(
        [1 / (count + 2)] * (count + 2)
    )


def test_binding_count_does_not_duplicate_a_meaning_in_operand_allocation():
    from dataclasses import replace

    from slang_core.models.relational import OperandRequirement
    from slang_core.models.semantic import Composition

    odds = []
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
        new = next(
            s.weight
            for p, s in state.parents()
            if dict(p).get(("x", "field")) == "seen"
        )
        old = next(
            s.weight
            for p, s in state.parents()
            if dict(p).get((existing[0], "field")) == "seen"
        )
        odds.append(new / old)
    assert odds == pytest.approx([0.05 / 0.95] * 3)


def test_an_additional_answer_does_not_reduce_an_existing_answer_weight():
    from math import log

    from slang_core.inference._answers import QueryEvaluation

    heap = ConceptHeap({k: Concept(k) for k in ("x", "y", "field", "a", "b")})
    state = Memory(heap)
    reading = EvaluatedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    original = None
    for local in [{("x", "field"): "a"}, {("x", "field"): "a", ("y", "field"): "b"}]:
        query = QueryEvaluation(state, local, 1.0)
        for _ in query.add_steps(reading, log(0.4)):
            pass
        rows = query.answers
        answer = next(row.weight for row in rows if row.value == "a")
        if original is None:
            original = answer
        assert answer == pytest.approx(original)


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
        reading = EvaluatedInterpretation.prepare(
            Interpretation.of(BoundOperation("read", subject, "field"))
        )
        list(query.add_steps(reading, 0.0))
    # A complete match and a zero match retain their own 95:5 and 5:95 odds.
    assert [row.value for row in query.answers] == [None, "a", None, "a"]
    assert [row.weight for row in query.answers] == pytest.approx(
        [0.05, 0.95, 0.95, 0.05]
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
    reading = EvaluatedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    list(query.add_steps(reading, 0.0))
    assert len(query.answers) == count + 1
    assert query.answers[0].value is None
    assert query.answers[0].weight == pytest.approx(0.05)
    assert [row.weight for row in query.answers[1:]] == pytest.approx([0.95] * count)


def test_equal_query_interpretations_remain_separate(monkeypatch):
    from slang_core.inference._answers import QueryEvaluation

    heap = ConceptHeap({k: Concept(k) for k in ("x", "field", "a")})
    query = QueryEvaluation(Memory(heap), {("x", "field"): "a"}, 1.0)
    monkeypatch.setattr(
        query.choices, "contributions", lambda *a, **kw: iter((("x", 1.0),))
    )
    reading = EvaluatedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    for _ in range(2):
        list(query.add_steps(reading, 0.0))
    assert [row.value for row in query.answers] == [None, "a", None, "a"]
    assert [row.weight for row in query.answers] == pytest.approx([0.05, 0.95] * 2)


def test_description_outcomes_preserve_their_own_raw_factors(monkeypatch):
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
        reading = EvaluatedInterpretation.prepare(
            Interpretation.of(BoundOperation("read", subject, "field"))
        )
        list(query.add_steps(reading, 0.0))
    assert len(query.answers) == 8
    assert [row.weight for row in query.answers] == pytest.approx([0.05, 0.95] * 4)


def test_unanswered_factor_waits_for_the_best_match(monkeypatch):
    from slang_core.inference._answers import QueryEvaluation

    heap = ConceptHeap({k: Concept(k) for k in ("x", "field", "a", "b")})
    query = QueryEvaluation(Memory(heap), {("x", "field"): "a"}, 1.0)
    monkeypatch.setattr(
        query.choices,
        "contributions",
        lambda *args, **kwargs: iter((("x", 0.2), ("x", 1.0))),
    )
    reading = EvaluatedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    steps = query.add_steps(reading, 0.0)
    for _ in steps:
        if query.answers:
            break
    # An existing match has a final factor immediately. The new alternative
    # depends on the still-pending maximum, so it cannot yet be returned.
    assert [a.value for a in query.answers] == ["a"]
    assert query.answers[0].weight == pytest.approx(0.05 + 0.9 * 0.2)
    list(steps)
    assert query.answers[0].value is None
    assert query.answers[0].weight == pytest.approx(0.05)


def test_empty_read_and_empty_write_use_the_same_new_factor():
    from slang_core.inference._answers import QueryEvaluation

    heap = ConceptHeap({k: Concept(k) for k in ("x", "field")})
    state = Memory(heap)
    query = QueryEvaluation(state, {}, 1.0)
    reading = EvaluatedInterpretation.prepare(
        Interpretation.of(BoundOperation("read", "x", "field"))
    )
    list(query.add_steps(reading, 0.0))
    assert len(query.answers) == 1
    assert query.answers[0].value is None
    assert query.answers[0].log_weight == state.selection_weights.log_weights(())[0]
