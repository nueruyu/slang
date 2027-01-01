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
