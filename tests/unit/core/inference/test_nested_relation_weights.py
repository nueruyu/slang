"""Each nested selection contributes once (possibility-evaluation.md)."""

from math import exp

import pytest
from slang_core import FormationSource
from slang_core.implementations.search._forest import FormationStore
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import FormationMeanings, InferencePhase, interpret_all
from slang_core.models.common import UNION
from slang_core.models.memory import Memory
from slang_core.models.possibility import RelationalChoices
from slang_core.models.relational import Operation, ResultKind, Shape, Slot
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import Concept


def nested_operands(depth, *, inner_options=1):
    atom = Shape("atom")
    concepts = {name: Concept(name) for name in ("field", "value")}
    concepts.update(
        {name: Concept(name, attributes={"field": set()}) for name in ("a", "b")}
    )
    leaves = tuple(
        Formation(Occurrence("leaf", concepts[name], atom), (), atom)
        for name in ("a", "b")
    )
    modifier = Shape(
        "modifier",
        declared_slots=(
            Slot(
                "after",
                "atom",
                effect=Operation(
                    ResultKind.EXPRESSION, target=0, attribute="field", action=UNION
                ),
            ),
        ),
        result=0,
    )
    choices = []
    for index in range(inner_options):
        concept = Concept(f"modifier{index}", attributes={"field": {"value"}})
        concepts[concept.id] = concept
        choices.extend(
            Formation(Occurrence("inner", concept, modifier), (leaf,), atom)
            for leaf in leaves
        )
    for index in range(depth):
        concept = Concept(f"outer{index}", attributes={"field": {"value"}})
        concepts[concept.id] = concept
        choices = [
            Formation(Occurrence(f"outer{index}", concept, modifier), (child,), atom)
            for child in choices
        ]
    return concepts, tuple(choices)


def weights(concepts, formations, route):
    state = Memory(ConceptHeap(concepts))
    if route == "compiled":
        return [
            exp(row.log_prior) for row in interpret_all(formations, state.heap.space)
        ]
    if route == "selected":
        meanings = FormationMeanings(state, FormationStore(formations))
        return [
            exp(row.log_prior)
            for formation in formations
            for row in meanings.evaluate(formation)
            if not isinstance(row, InferencePhase)
        ]
    if route == "packed":
        first = formations[0]
        formations = (
            RelationalChoices(
                frozenset(formations), first.shape, first.exposed, first.extent
            ),
        )
    return [exp(row.log_weight) for row in FormationSource(state, formations).relations]


@pytest.mark.parametrize("route", ["relations", "packed", "compiled", "selected"])
@pytest.mark.parametrize("depth", [0, 1, 3, 8])
def test_fitting_outer_relations_do_not_reallocate_inner_choices(route, depth):
    concepts, formations = nested_operands(depth)
    actual = weights(concepts, formations, route)
    # Two leaf choices, one fitting connection at every outer level.
    assert sorted(actual) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("route", ["relations", "packed", "compiled", "selected"])
@pytest.mark.parametrize("depth", [1, 3])
def test_a_new_local_choice_is_allocated_once_not_per_descendant(route, depth):
    concepts, formations = nested_operands(depth, inner_options=2)
    actual = weights(concepts, formations, route)
    # Two leaves times two inner operations; outer levels add no choices.
    assert sorted(actual) == pytest.approx([1.0] * 4)


@pytest.mark.parametrize("route", ["relations", "packed", "compiled", "selected"])
def test_outer_missing_attribute_keeps_its_own_inference_alternatives(route):
    concepts, inner = nested_operands(0)
    concepts["location"] = Concept("location")
    concepts["query"] = Concept("query")
    shape = Shape(
        "query",
        declared_slots=(
            Slot(
                "after",
                "atom",
                effect=Operation(
                    ResultKind.QUERY, target=0, attribute="location", action="read"
                ),
            ),
        ),
        result=0,
    )
    roots = tuple(
        Formation(Occurrence("query", concepts["query"], shape), (child,), child.output)
        for child in inner
    )
    actual = weights(concepts, roots, route)
    # Each inner choice has unit weight; missing/inferred factors are 0.05 and 1.
    assert sorted(actual) == pytest.approx(sorted([0.05, 1.0] * 2))
