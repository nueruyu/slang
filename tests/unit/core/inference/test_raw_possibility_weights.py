"""World factors depend on fit, never on sibling count or local normalization."""

from dataclasses import replace
from math import exp, log

import pytest
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.memory import Memory
from slang_core.models.possibility import (
    ConceptSelectionWeights,
    EvaluatedInterpretation,
    Interpretation,
    Novelty,
)
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Concept


@pytest.mark.parametrize("count", [1, 2, 10])
def test_fitting_operands_keep_unit_weight_with_any_number_of_siblings(count):
    fresh, existing = Novelty().weights((1.0,) * count)
    assert fresh == pytest.approx(0.05)
    assert existing == pytest.approx([1.0] * count)


def test_operand_fit_supplies_each_factor_without_a_group_correction():
    fresh, existing = Novelty().weights((0.0, 0.5, 1.0))
    assert fresh == pytest.approx(0.05)
    assert existing == pytest.approx([0.05, 0.525, 1.0])


@pytest.mark.parametrize("count", [1, 2, 10])
def test_existing_concept_factors_do_not_compete_for_a_fixed_mass(count):
    factors = tuple(map(exp, ConceptSelectionWeights().log_weights((1.0,) * count)))
    assert factors == pytest.approx([0.05, *([0.95] * count)])


def test_semantic_match_uses_its_own_linear_factor_not_softmax():
    factors = tuple(map(exp, ConceptSelectionWeights().log_weights((0.0, 0.5, 1.0))))
    assert factors == pytest.approx([0.05, 0.05, 0.5, 0.95])


@pytest.mark.parametrize("count", [1, 3])
def test_operation_outcomes_preserve_each_evaluated_weight(monkeypatch, count):
    from slang_core.inference import _updates
    from slang_core.inference._concept_lookup import ConceptLookup

    state = Memory(ConceptHeap({k: Concept(k) for k in ("x", "field", "v")}))
    reading = EvaluatedInterpretation.prepare(
        Interpretation.of(BoundOperation("input", "x", "field", "v"))
    )
    monkeypatch.setattr(
        _updates, "infer_parents", lambda *a, **kw: ({} for _ in range(count))
    )
    monkeypatch.setattr(
        _updates._InputEvaluation,
        "revise",
        lambda self, support, local: replace(support, log_weight=log(0.4)),
    )
    rows = [
        row
        for row in _updates.update_steps(
            state, [reading], 1.0, choices=ConceptLookup(state)
        )
        if isinstance(row, _updates.Update)
    ]
    assert len(rows) == count
    actual = [row.support.weight for row in rows]
    assert actual == pytest.approx([0.4] * count)


def test_multiple_reads_do_not_divide_the_interpretation_weight(monkeypatch):
    from slang_core.inference._answers import QueryEvaluation

    state = Memory(ConceptHeap({k: Concept(k) for k in ("x", "a", "b", "v")}))
    local = {("x", "a"): "v", ("x", "b"): "v"}
    for axes in [("a",), ("a", "b")]:
        query = QueryEvaluation(state, local, 1.0)
        monkeypatch.setattr(
            query.choices, "contributions", lambda *a, **k: iter((("x", 1.0),))
        )
        reading = EvaluatedInterpretation.prepare(
            Interpretation.of(*(BoundOperation("read", "x", axis) for axis in axes))
        )
        list(query.add_steps(reading, log(0.4)))
        assert [a.weight for a in query.answers] == pytest.approx(
            [0.02, 0.38] * len(axes)
        )


@pytest.mark.parametrize("novel", [False, True])
def test_root_position_does_not_add_a_hidden_penalty(novel):
    from slang_core.inference import weigh_interpretations
    from slang_core.models.relational import Shape
    from slang_core.models.relational._formation import Formation, Occurrence
    from slang_core.models.semantic import SemanticSpace

    concept = Concept("term")
    shape = Shape("atom")
    root = Formation(Occurrence(0, concept, shape, prior=0.4, novel=novel), (), shape)
    reading = Interpretation(root, (), frozenset())
    (weighted,) = weigh_interpretations((reading,), SemanticSpace([concept]))
    assert exp(weighted.log_prior) == pytest.approx(0.4)


def test_each_world_uses_its_actual_operand_fit_without_maximum_correction():
    from slang_core.inference import weigh_interpretations
    from slang_core.models.relational import OperandRequirement
    from slang_core.models.semantic import SemanticSpace

    space = SemanticSpace(
        [
            Concept("field"),
            Concept("owned", attributes={"field": set()}),
            Concept("missing"),
        ]
    )
    required = OperandRequirement("op", 0, "owned", frozenset({"field"}))
    readings = tuple(
        Interpretation(
            None, (), frozenset(), requirements=(replace(required, meaning=bound),)
        )
        for bound in ("owned", "missing")
    )
    rows = weigh_interpretations(readings, space)
    owned = [r for r in rows if r.requirements[0].meaning == "owned"]
    missing = [r for r in rows if r.requirements[0].meaning == "missing"]
    assert [exp(r.log_prior) for r in owned] == pytest.approx([1.0])
    # An existing fitting candidate sets the new factor to the floor; the
    # nonfitting candidate keeps its own floor, not the fitting candidate's score.
    assert [exp(r.log_prior) for r in missing] == pytest.approx([0.05, 0.05])
