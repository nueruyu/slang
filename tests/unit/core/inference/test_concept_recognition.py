"""Concept recognition applies with or without surrounding connections."""

from math import exp

import pytest
from slang_core import FormationSource
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import interpret_all
from slang_core.models.common import UNION
from slang_core.models.memory import Memory
from slang_core.models.possibility import RelationalChoices
from slang_core.models.relational import Operation, ResultKind, Shape, Slot
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import Concept


def evaluate(concepts, formations, route):
    space = ConceptHeap({c.id: c for c in concepts})
    if route == "compiled":
        return [
            (row.formation, exp(row.log_prior))
            for row in interpret_all(formations, space.space)
        ]
    if route == "packed":
        first = formations[0]
        formations = (
            RelationalChoices(
                frozenset(formations), first.shape, first.exposed, first.extent
            ),
        )
    return [
        (row.formation, exp(row.log_weight))
        for row in FormationSource(Memory(space), formations).relations
    ]


@pytest.mark.parametrize("route", ["relations", "packed", "compiled"])
def test_known_and_new_concepts_are_weighed_without_slots(route):
    atom = Shape("atom")
    known, new = Concept("known"), Concept("new")
    formations = (
        Formation(Occurrence("input", known, atom), (), atom),
        Formation(Occurrence("input", new, atom, novel=True), (), atom),
    )
    actual = {
        node.source.concept.id: weight
        for node, weight in evaluate((known, new), formations, route)
    }
    assert actual == pytest.approx({"known": 1, "new": 0.05})


@pytest.mark.parametrize("route", ["relations", "compiled"])
def test_an_existing_concept_at_another_extent_does_not_lower_novelty(route):
    atom = Shape("atom")
    known, new = Concept("known"), Concept("new")
    formations = (
        Formation(Occurrence("other", known, atom), (), atom),
        Formation(Occurrence("input", new, atom, novel=True), (), atom),
    )
    actual = {
        node.source.concept.id: weight
        for node, weight in evaluate((known, new), formations, route)
    }
    assert actual == pytest.approx({"known": 1, "new": 1})


@pytest.mark.parametrize("route", ["relations", "packed", "compiled"])
@pytest.mark.parametrize("owned, new_weight", [(True, 0.05), (False, 1)])
def test_a_compound_competes_with_a_new_concept_covering_the_same_extent(
    route, owned, new_weight
):
    atom = Shape("atom")
    field, value, new = Concept("field"), Concept("value"), Concept("new")
    subject = Concept("subject", attributes={"field": set()} if owned else {})
    modifier = Concept("modifier", attributes={"field": {"value"}})
    shape = Shape(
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
    leaf = Formation(Occurrence(1, subject, atom), (), atom)
    compound = Formation(Occurrence(0, modifier, shape), (leaf,), atom)
    unknown = Formation(
        Occurrence("whole", new, atom, extent=frozenset({0, 1}), novel=True), (), atom
    )
    result = evaluate(
        (field, value, subject, modifier, new), (compound, unknown), route
    )
    assert [weight for node, weight in result if node.source.novel] == pytest.approx(
        [new_weight]
    )
    expected = [1] if owned else [0.05, 1]
    assert sorted(
        weight for node, weight in result if not node.source.novel
    ) == pytest.approx(expected)


@pytest.mark.parametrize("route", ["relations", "packed", "compiled"])
@pytest.mark.parametrize("depth", [1, 4])
def test_inner_new_recognition_is_carried_once_through_fitting_relations(route, depth):
    atom = Shape("atom")
    field, value = Concept("field"), Concept("value")
    known = Concept("known", attributes={"field": set()})
    new = Concept("new")
    modifier = Concept("modifier", attributes={"field": {"value"}})
    shape = Shape(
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
    forms = tuple(
        Formation(Occurrence("input", c, atom, novel=c == new), (), atom)
        for c in (known, new)
    )
    for level in range(depth):
        forms = tuple(
            Formation(Occurrence(level, modifier, shape), (child,), atom)
            for child in forms
        )
    result = evaluate((field, value, known, new, modifier), forms, route)
    assert sorted(weight for _, weight in result) == pytest.approx([0.05, 1])


def test_world_local_context_changes_recognition_without_mixing_worlds():
    atom = Shape("atom")
    field, value = Concept("field"), Concept("value")
    subject, new = Concept("subject"), Concept("new")
    modifier = Concept("modifier", attributes={"field": {"value"}})
    shape = Shape(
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
    leaf = Formation(Occurrence(1, subject, atom), (), atom)
    compound = Formation(Occurrence(0, modifier, shape), (leaf,), atom)
    unknown = Formation(
        Occurrence("whole", new, atom, extent=frozenset({0, 1}), novel=True), (), atom
    )
    state = Memory(
        ConceptHeap({c.id: c for c in (field, value, subject, new, modifier)})
    )
    state.publish([{}, {("subject", "field"): frozenset()}])
    rows = list(FormationSource(state, (compound, unknown)).relations)
    assert sorted(
        exp(r.log_weight) for r in rows if r.formation.source.novel
    ) == pytest.approx([0.05, 1])
