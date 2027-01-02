"""Answers and following inputs progress before sibling readings finish."""

import pytest
from slang_core import Inference
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import (
    InferencePhase,
    ObservationSource,
    ReadingSource,
    SearchBudget,
)
from slang_core.models.memory import Memory
from slang_core.models.possibility import EvaluatedInterpretation, Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Concept


class SlowSource(ObservationSource):
    def __init__(self, first, last):
        self.first = first
        self.last = last
        self.finished = False

    def prepare(self):
        yield

    def interpretations(self):
        return (
            r for r in self.interpretation_steps() if not isinstance(r, InferencePhase)
        )

    def interpretation_steps(self):
        yield EvaluatedInterpretation.prepare(self.first)
        for _ in range(500):
            yield InferencePhase.RELATION
        self.finished = True
        yield EvaluatedInterpretation.prepare(self.last)


def memory():
    vocabulary = {
        name: Concept(name) for name in ("cup", "dog", "kitchen", "garden", "location")
    }
    return Memory(ConceptHeap(vocabulary))


def read(subject="cup"):
    return Interpretation.of(BoundOperation("read", subject, "location"))


def write(subject, value):
    return BoundOperation("input", subject, "location", value)


def first_answer(task):
    ticks = iter(range(100000))
    for _ in range(400):
        result = task.run(SearchBudget(total_seconds=12), clock=lambda: next(ticks))
        if result.answers:
            assert not result.meaning_complete
            assert not result.weights_complete
            return result
        assert not result.meaning_complete
    pytest.fail("No answer before the delayed readings completed")


def test_query_evaluates_its_first_reading_without_waiting_for_the_rest():
    state = memory()
    state.publish([{("cup", "location"): "kitchen"}])
    source = SlowSource(read(), read("dog"))
    task = Inference(state, (source,))
    partial = first_answer(task)
    assert not source.finished
    assert any(a.value == "kitchen" for a in partial.answers)
    full = task.run()
    assert full.weights_complete and source.finished
    assert any(a.value == "kitchen" for a in full.answers)
    task.close()


def test_following_question_uses_an_unpublished_world():
    state = memory()
    source = SlowSource(
        Interpretation.of(write("cup", "kitchen")),
        Interpretation.of(write("cup", "garden")),
    )
    task = Inference(state, (source, ReadingSource(state, (read(),))))
    partial = first_answer(task)
    assert not source.finished
    assert any(a.value == "kitchen" for a in partial.answers)
    assert not state.heap.facts() and not state.branches
    full = task.run()
    assert source.finished and full.meaning_complete
    assert {a.value for a in full.answers} >= {"kitchen", "garden"}
    assert {dict(p)[("cup", "location")] for p, _ in state.branches} == {
        "kitchen",
        "garden",
    }
    task.close()


def test_cancelled_continuations_leave_no_speculative_memory():
    state = memory()
    source = SlowSource(
        Interpretation.of(write("cup", "kitchen")),
        Interpretation.of(write("cup", "garden")),
    )
    task = Inference(state, (source, ReadingSource(state, (read(),))))
    partial = first_answer(task)
    task.close()
    assert not state.heap.temporary_active
    assert not state.heap.facts() and not state.branches
    assert any(a.value == "kitchen" for a in partial.answers)


def test_worlds_keep_the_joint_assignment_through_following_inputs():
    state = memory()
    source = SlowSource(
        Interpretation.of(write("cup", "kitchen"), write("dog", "garden")),
        Interpretation.of(write("cup", "garden"), write("dog", "kitchen")),
    )
    task = Inference(state, (source, ReadingSource(state, (read(),))))
    first_answer(task)
    assert not source.finished
    task.run()
    pairs = [
        (dict(p)[("cup", "location")], dict(p)[("dog", "location")])
        for p, _ in state.branches
    ]
    assert sorted(pairs) == [("garden", "kitchen"), ("kitchen", "garden")]
    task.close()


def test_later_query_interpretation_preserves_statement_continuations():
    state = memory()
    state.publish([{("cup", "location"): "garden"}])
    before = state.heap.facts()
    source = SlowSource(Interpretation.of(write("cup", "kitchen")), read())
    task = Inference(state, (source, ReadingSource(state, (read(),))))
    first_answer(task)
    assert not source.finished
    full = task.run()
    assert {a.value for a in full.answers} >= {"garden", "kitchen"}
    assert state.heap.facts() == before
    task.close()


def conflicting_fields(count):
    from slang_core.models.common import NEGATED
    from slang_core.models.semantic import Composition

    concepts = {name: Concept(name) for name in ("item", "value")}
    concepts.update({f"field{i}": Concept(f"field{i}") for i in range(count)})
    state = Memory(ConceptHeap(concepts))
    with state.heap.temporary():
        subject = state.heap.create(Composition({"item"}))
        state.heap.commit({(subject, f"field{i}"): "value" for i in range(count)})
    operations = tuple(
        BoundOperation(NEGATED, subject, f"field{i}", "value") for i in range(count)
    )
    sources = (
        ReadingSource(state, (Interpretation.of(*operations),)),
        ReadingSource(
            state, (Interpretation.of(BoundOperation("read", subject, "field0")),)
        ),
    )
    return state, sources


def test_numeric_alternatives_reach_following_query_without_full_expansion(monkeypatch):
    from slang_core.inference import _updates

    original = _updates.apply_plan
    evaluated = 0

    def counted(*args):
        nonlocal evaluated
        for outcome in original(*args):
            evaluated += 1
            yield outcome

    monkeypatch.setattr(_updates, "apply_plan", counted)
    state, sources = conflicting_fields(20)
    before = state.heap.facts()
    task = Inference(state, sources)
    partial = first_answer(task)
    # A million numeric combinations exist, but no complete product is needed.
    assert 0 < evaluated < 2**20
    assert partial.answers
    assert not partial.weights_complete
    task.close()
    assert state.heap.facts() == before
    assert not state.branches


def test_final_normalization_preserves_equal_outcome_weights():
    from math import exp, fsum

    state, sources = conflicting_fields(3)
    task = Inference(state, sources)
    first_answer(task)
    full = task.run()
    assert full.weights_complete
    assert len(state.branches) == 8
    assert [s.weight for _, s in state.branches] == pytest.approx([1 / 8] * 8)
    assert len(full.answers) == 8
    assert [exp(a.log_weight) for a in full.answers] == pytest.approx([1 / 8] * 8)
    assert fsum(a.weight for a in full.execution.candidates) == pytest.approx(1)
    task.close()


def test_query_streams_remembered_matches_before_finishing_the_read(monkeypatch):
    from slang_core.inference._answers import QueryEvaluation
    from slang_core.inference._concept_lookup import ConceptLookup

    state = memory()
    local = {("cup", "location"): "kitchen", ("dog", "location"): "garden"}
    original = ConceptLookup.contributions
    visited = []

    def counted(self, *args, **kwargs):
        for subject, weight in original(self, *args, **kwargs):
            visited.append(subject)
            yield subject, weight

    monkeypatch.setattr(ConceptLookup, "contributions", counted)
    query = QueryEvaluation(state, local, 1)
    steps = query.add_steps(EvaluatedInterpretation.prepare(read()), 0)
    for _ in steps:
        if any(answer.value == "kitchen" for answer in query.answers):
            break
    assert visited == ["cup"]
    for _ in steps:
        pass
    assert visited == ["cup", "dog"]
    assert any(answer.value == "kitchen" for answer in query.answers)


def test_initial_ownership_alternatives_are_prepared_only_in_selected_worlds(
    monkeypatch,
):
    concepts = {name: Concept(name) for name in ("cup", "kitchen", "location")}
    concepts.update({f"field{i}": Concept(f"field{i}") for i in range(20)})
    state = Memory(ConceptHeap(concepts))
    state.publish([{("cup", "location"): "kitchen"}])
    for index in range(20):
        field = f"field{index}"
        state.publish([{("cup", field): frozenset()}, {("cup", field): None}])
    contexts = Memory.ownership_contexts
    parents = Memory.parents
    explored = 0

    def scoped_contexts(self, subjects=None):
        assert self is not state, "Preparation expanded ownership across all worlds"
        yield from contexts(self, subjects)

    def counted_parents(self):
        nonlocal explored
        for row in parents(self):
            if self is state:
                explored += 1
            yield row

    monkeypatch.setattr(Memory, "ownership_contexts", scoped_contexts)
    monkeypatch.setattr(Memory, "parents", counted_parents)
    task = Inference(state, (ReadingSource(state, (read(),)),))
    try:
        partial = first_answer(task)
        assert any(answer.value == "kitchen" for answer in partial.answers)
        assert 0 < explored < 32
    finally:
        task.close()


def test_unpublished_subject_cannot_be_read_from_another_world():
    from slang_core.inference._answers import QueryEvaluation
    from slang_core.models.memory import Presence, Support
    from slang_core.models.possibility import Worldline
    from slang_core.models.semantic import Composition

    state = memory()
    with state.heap.temporary():
        subject = state.heap.create(Composition({"cup"}))
        reading = EvaluatedInterpretation.prepare(read(subject))
        present = {
            (subject, Presence()): subject,
            (subject, "location"): "kitchen",
        }
        state.in_world(Worldline(None, frozenset(present.items()), Support()))
        for local, expected in ((present, "kitchen"), ({}, None)):
            query = QueryEvaluation(state, local, 1)
            for _ in query.add_steps(reading, 0):
                pass
            assert [answer.value for answer in query.answers] == [expected]


def test_later_operations_use_the_same_weights_as_separate_observations():
    from slang_core import observe
    from slang_core.inference import Observation
    from slang_core.models.common import UNION

    pipelined, first_sources = conflicting_fields(3)
    serial, serial_sources = conflicting_fields(3)
    # One shared concrete subject makes allocation order irrelevant here.
    subject = next(iter(pipelined.heap.instances("item")))
    second = Interpretation.of(BoundOperation(UNION, subject, "field0", "value"))
    query = Interpretation.of(BoundOperation("read", subject, "field0"))
    task = Inference(
        pipelined,
        (
            first_sources[0],
            ReadingSource(pipelined, (second,)),
            ReadingSource(pipelined, (query,)),
        ),
    )
    actual = task.run().execution
    for readings in (serial_sources[0].readings, (second,), (query,)):
        expected = observe(serial, Observation(readings))

    def worlds(state):
        return sorted(
            (repr(sorted(local.items(), key=repr)), weight)
            for local, weight in state.worlds()
        )

    left, right = worlds(pipelined), worlds(serial)
    assert [facts for facts, _ in left] == [facts for facts, _ in right]
    assert [w for _, w in left] == pytest.approx([w for _, w in right], abs=1e-12)
    a = sorted((repr(c.value), c.log_weight) for c in actual.candidates)
    b = sorted((repr(c.value), c.log_weight) for c in expected.candidates)
    assert [v for v, _ in a] == [v for v, _ in b]
    assert [w for _, w in a] == pytest.approx([w for _, w in b], abs=1e-12)
    task.close()


def test_temporary_derived_fields_do_not_change_the_published_prefix():
    from slang_core.models.semantic import SemanticVector

    state = memory()
    state.publish([{("cup", "location"): "kitchen"}])
    before = state.heap.facts()
    with state.heap.temporary():
        value = state.heap.derive(SemanticVector({}), {"location": "garden"})
        assert state.heap.read(value, "location") == "garden"
        assert state.heap.facts() == before
    assert state.heap.facts() == before


def test_shared_readings_do_not_replay_completed_work():
    from slang_core.implementations.search._source_cache import SourceCache

    source = SlowSource(read(), read("dog"))
    prepared = SourceCache(source)
    for _ in prepared.prepare_steps():
        pass
    first = tuple(prepared.readings)
    second = tuple(prepared.readings)
    assert any(isinstance(row, InferencePhase) for row in first)
    assert len(second) == 2
    assert all(isinstance(row, EvaluatedInterpretation) for row in second)
    assert (
        tuple(row for row in first if isinstance(row, EvaluatedInterpretation))
        == second
    )


def test_new_outcome_registers_presence_before_any_continuation():
    from slang_core.inference._apply import apply_plan
    from slang_core.inference._plans import _Plan
    from slang_core.models.memory import Support
    from slang_core.models.semantic import Composition

    state = memory()
    with state.heap.temporary():
        subject = state.heap.create(Composition({"cup"}))
        plan = _Plan(Support(), (write(subject, "kitchen"),), (), frozenset({subject}))
        assert next(apply_plan(state, plan, {}))
        assert subject in state.heap.conditional


@pytest.mark.parametrize("alternative", ["right", None], ids=["values", "ownership"])
def test_query_does_not_wait_for_the_initial_memory_world_product(
    monkeypatch, alternative
):
    concepts = {name: Concept(name) for name in ("object", "left", "right")}
    concepts.update({f"field{i}": Concept(f"field{i}") for i in range(20)})
    state = Memory(ConceptHeap(concepts))
    for i in range(20):
        state.publish(
            [
                {("object", f"field{i}"): "left"},
                {("object", f"field{i}"): alternative},
            ]
        )
    visited = 0
    original = state.parents

    def parents():
        nonlocal visited
        for world in original():
            visited += 1
            yield world

    monkeypatch.setattr(state, "parents", parents)
    query = Interpretation.of(BoundOperation("read", "object", "field0"))
    task = Inference(state, (ReadingSource(state, (query,)),))
    partial = first_answer(task)
    assert any(a.value == "left" for a in partial.answers)
    assert 0 < visited < 32
    task.close()


def test_proposition_only_query_uses_a_preceding_unpublished_world():
    from dataclasses import replace

    state = memory()
    statement = Interpretation.of(write("cup", "kitchen"))
    question = replace(statement, verifying=True)
    task = Inference(
        state, (ReadingSource(state, (statement,)), ReadingSource(state, (question,)))
    )
    result = task.run()
    assert result.execution.query
    assert result.execution.candidates == ()
    assert result.execution.verification == (1.0,)
    task.close()


def test_proposition_check_is_returned_before_sibling_readings_complete():
    from dataclasses import replace

    state = memory()
    state.publish([{("cup", "location"): "kitchen"}])
    first = replace(Interpretation.of(write("cup", "kitchen")), verifying=True)
    last = replace(Interpretation.of(write("cup", "garden")), verifying=True)
    source = SlowSource(first, last)
    task = Inference(state, (source,))
    ticks = iter(range(100000))
    for _ in range(400):
        result = task.run(SearchBudget(total_seconds=12), clock=lambda: next(ticks))
        if result.verifications:
            break
    else:
        pytest.fail("Proposition checks waited for the complete reading stream")
    assert not source.finished
    assert not result.weights_complete
    assert [v.weight for v in result.verifications] == [1.0]
    final = task.run()
    assert final.execution.verification == (1.0, 0.0)
    assert [v.weight for v in final.verifications] == [1.0, 0.0]
    task.close()
