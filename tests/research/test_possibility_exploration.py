"""Shared storage preserves exact weights without an eager world product."""

from itertools import islice
from math import exp

import pytest
from slang_core.inference import (
    EvaluationBudget,
    FormationSource,
    RelationalChoices,
    RelationEvaluator,
    expand_choices,
)
from slang_core.inference._optimization._forest import FormationStore
from slang_core.inference.slots import Formation, Occurrence
from slang_core.memory import ConceptHeap, Memory
from slang_core.relational import Operation, ResultKind, Shape, Slot
from slang_core.semantic import Concept
from slang_language import Engine, load_knowledge


def nested_choices(count):
    atom = Shape("atom")
    concepts = {name: Concept(name) for name in ("head", "wrapper", "op", "location")}
    concepts["head"] = Concept("head", attributes={"location": frozenset()})
    head = Formation(Occurrence("head", concepts["head"], atom), (), atom)
    choices = []
    for i in range(count):
        options = []
        for j in range(2):
            name = f"value-{i}-{j}"
            concepts[name] = Concept(name)
            options.append(Formation(Occurrence(i, concepts[name], atom), (), atom))
        choices.append(
            RelationalChoices(frozenset(options), atom, atom, frozenset({i}))
        )
    wrapper = Shape(
        "wrapper",
        declared_slots=tuple(Slot("after", "atom") for _ in range(count + 1)),
        result=0,
    )
    inner = Formation(
        Occurrence("wrapper", concepts["wrapper"], wrapper), (head, *choices), atom
    )
    shape = Shape(
        "op",
        declared_slots=(
            Slot(
                "after",
                "atom",
                effect=Operation(
                    ResultKind.STATEMENT,
                    target=0,
                    attribute="location",
                    action="input",
                ),
            ),
        ),
    )
    root = Formation(Occurrence("op", concepts["op"], shape), (inner,), shape)
    return concepts, root


def test_nested_independent_choices_are_not_expanded_for_relation_evaluation(
    monkeypatch,
):
    concepts, root = nested_choices(20)
    state = Memory(ConceptHeap(concepts))
    source = FormationSource(state, (root,))

    def forbidden(*args, **kwargs):
        raise AssertionError("Relation preparation expanded complete combinations")

    from slang_core.inference._optimization import _forest

    original = _forest.expand_choices
    monkeypatch.setattr(_forest, "expand_choices", forbidden)
    for _ in source.prepare():
        pass
    assert (
        len(
            tuple(
                source.store.operands(
                    root.arguments[0], RelationEvaluator.operand_dependencies
                )
            )
        )
        == 1
    )
    assert not source.meanings
    monkeypatch.setattr(_forest, "expand_choices", original)
    selected = list(islice(source.relations, 3))
    assert len(selected) == 3
    assert all(exp(row.log_weight) == 1 for row in selected)
    assert not source.meanings


def test_projected_relation_results_and_weights_match_full_expansion():
    concepts, root = nested_choices(3)
    state = Memory(ConceptHeap(concepts))
    source = FormationSource(state, (root,))
    actual = tuple(source.relations)
    evaluator = RelationEvaluator(
        state.heap.space,
        heap=state.heap,
        local={},
        subjects=state.ownership_subjects(concepts),
    )
    explicit = tuple(expand_choices(root))
    catalogs = tuple(evaluator.inspect(node) for node in explicit)
    weights = evaluator.weights(catalogs)
    expected = tuple(row for catalog in catalogs for row in weights.weigh(catalog))
    assert len(actual) == len(expected) == 8
    assert {r.formation for r in actual} == {r.formation for r in expected}
    assert {r.requirements for r in actual} == {r.requirements for r in expected}
    assert sorted(r.log_weight for r in actual) == pytest.approx(
        sorted(r.log_weight for r in expected)
    )


def test_nested_shared_selection_remains_correlated():
    concepts, root = nested_choices(2)
    inner = root.arguments[0]
    choice = inner.arguments[1]
    pair = Formation(inner.source, (inner.arguments[0], choice, choice), inner.output)
    outer = RelationalChoices(frozenset({pair}), pair.shape, pair.exposed, pair.extent)
    wrapper = Formation(root.source, (outer,), root.output)
    rows = tuple(expand_choices(wrapper))
    assert len(rows) == 2
    assert all(r.arguments[0].arguments[1] == r.arguments[0].arguments[2] for r in rows)
    assert (
        len(
            tuple(
                FormationStore((wrapper,)).operands(
                    wrapper.arguments[0], RelationEvaluator.operand_dependencies
                )
            )
        )
        == 1
    )


def test_closed_compositions_stay_shared_as_input_grows():
    knowledge = load_knowledge("datasets/spatial-world")
    counts = []
    for count in (2, 4, 6, 8):
        stream = Engine(knowledge).begin()
        stream.feed("light " * count + "cup")
        counts.append(len(stream.formations))
    assert counts == [counts[0]] * len(counts)


def test_relation_search_uses_relation_budget_after_preparation(monkeypatch):
    from slang_core.inference._formation_source import FormationSource

    task = Engine(load_knowledge("datasets/spatial-world")).evaluate(
        "red cup at kitchen"
    )
    result = task.run(EvaluationBudget(meaning_seconds=0))
    assert result.relation_complete
    visits = []

    # Ownership and search are bound lazily to each selected memory world.
    old = FormationSource.relation_steps

    def tracked(self):
        for relation in old(self):
            visits.append(relation)
            yield relation

    monkeypatch.setattr(FormationSource, "relation_steps", tracked)
    result = task.run(EvaluationBudget(0, 1))
    assert not visits and not result.readings
    result = task.run()
    assert result.meaning_complete and visits
    task.close()


def test_semantic_evaluator_does_not_allocate_relation_weights(monkeypatch):
    from slang_core.inference import SemanticEvaluator, _operations

    engine = Engine(load_knowledge("datasets/spatial-world"))
    formations = engine.compose("red")

    def forbidden(*args, **kwargs):
        raise AssertionError("Relation allocation inside semantic evaluation")

    monkeypatch.setattr(_operations, "weigh_interpretations", forbidden)
    evaluator = SemanticEvaluator(engine.knowledge.space)
    rows = [row for formation in formations for row in evaluator.evaluate(formation)]
    assert rows
    assert any(not formation.complete for formation in formations)


def test_search_does_not_seed_every_root_before_first_result(monkeypatch):
    from slang_core.inference._optimization._forest import FormationSearch

    shape = Shape("atom")
    concepts = {str(i): Concept(str(i)) for i in range(20)}
    roots = tuple(
        Formation(Occurrence(i, c, shape), (), shape)
        for i, c in enumerate(concepts.values())
    )
    state = Memory(ConceptHeap(concepts))
    evaluator = RelationEvaluator(state.heap.space)
    weights = evaluator.weights(tuple(evaluator.inspect(root) for root in roots))
    visited = []
    original = evaluator.inspect

    def inspect(node):
        visited.append(node)
        return original(node)

    monkeypatch.setattr(evaluator, "inspect", inspect)
    search = FormationSearch(FormationStore(roots)).explore(evaluator, weights)
    first = next(search)
    assert visited == [first.formation]
    remaining = tuple(search)
    assert len(remaining) == len(roots) - 1


def test_core_packing_does_not_require_text_partitions():
    from slang_core.inference import child_choices

    shape = Shape("atom")
    leaves = tuple(
        Formation(Occurrence(0, Concept(name), shape), (), shape) for name in ("a", "b")
    )
    (packed,) = child_choices(leaves)
    assert set(expand_choices(packed)) == set(leaves)


def test_preparation_does_not_project_or_evaluate_operand_candidates(monkeypatch):
    from slang_core.inference._relations import _Operand

    concepts, root = nested_choices(3)
    source = FormationSource(Memory(ConceptHeap(concepts)), (root,))

    def forbidden(*args, **kwargs):
        raise AssertionError("Operand candidates were evaluated before search")

    monkeypatch.setattr(source.store, "operands", forbidden)
    monkeypatch.setattr(RelationEvaluator, "ownership", forbidden)
    monkeypatch.setattr(_Operand, "fitness", forbidden)
    for _ in source.prepare():
        pass
    assert not source.meanings


def test_search_defers_unvisited_operand_scopes(monkeypatch):
    from dataclasses import replace

    from slang_core.inference._relations import _Operand

    concepts, root = nested_choices(3)
    head = root.arguments[0].arguments[0]
    small = replace(root, arguments=(head,))
    source = FormationSource(Memory(ConceptHeap(concepts)), (root, small))
    source.store._roots = (root, small)
    evaluated = []
    original = _Operand.fitness

    def fitness(requirement, *args, **kwargs):
        evaluated.append(requirement)
        return original(requirement, *args, **kwargs)

    monkeypatch.setattr(_Operand, "fitness", fitness)
    relations = iter(source.relations)
    assert next(relations).formation == small
    assert {r.target for r in evaluated} == {head.extent}
    assert len(tuple(relations)) == 8
    assert {r.target for r in evaluated} == {head.extent, root.arguments[0].extent}


def test_pausing_inside_operand_allocation_does_not_emit_partial_weights(monkeypatch):
    from slang_core.inference import EvaluationPhase
    from slang_core.inference._relations import _Operand

    concepts, root = nested_choices(3)
    source = FormationSource(Memory(ConceptHeap(concepts)), (root,))
    evaluated = []
    original = _Operand.fitness

    def fitness(requirement, *args, **kwargs):
        evaluated.append(requirement)
        return original(requirement, *args, **kwargs)

    monkeypatch.setattr(_Operand, "fitness", fitness)
    steps = source.relation_steps()
    # Projection and fitness are separate resumable units, with no meaning work.
    while not evaluated:
        assert next(steps) is EvaluationPhase.RELATION
    assert not source.meanings
    remaining = [r for r in steps if not isinstance(r, EvaluationPhase)]
    assert len(remaining) == 8
    assert all(r.log_weight == 0 for r in remaining)


def test_lazy_operand_weights_use_only_their_worlds_ownership():
    concepts, root = nested_choices(0)
    concepts["head"] = Concept("head")
    concepts["color"] = Concept("color")
    state = Memory(ConceptHeap(concepts))
    state.publish(
        [
            {("head", "location"): frozenset()},
            {("head", "color"): frozenset()},
        ]
    )
    rows = tuple(FormationSource(state, (root,)).relations)
    assert len(rows) == 3
    owned = [r for r in rows if "location" in r.requirements[0].owned]
    missing = [r for r in rows if "location" not in r.requirements[0].owned]
    assert len(owned) == 1 and owned[0].log_weight == 0
    assert not owned[0].inferred_attributes
    assert sorted(exp(r.log_weight) for r in missing) == pytest.approx(
        [1 / 21, 20 / 21]
    )
    assert len({r.ownership_context for r in rows}) == 2
