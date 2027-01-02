from itertools import islice, product
from math import prod

import pytest
from slang_core.implementations.execution._work import Work
from slang_core.models.possibility import (
    Alternatives,
    combinations,
    ranked_combinations,
)


def test_independent_choices_do_not_expand_the_product_before_demand():
    visited = []

    def options(index):
        for value in (0, 1):
            visited.append((index, value))
            yield value

    choices = Alternatives(combinations(options(i) for i in range(20)))
    assert visited == []
    assert next(iter(choices)) == (0,) * 20
    assert len(visited) == 20
    assert len(choices.evaluated) == 1
    assert not choices.complete
    assert next(iter(choices)) == (0,) * 20
    assert len(visited) == 20


def test_lazy_product_preserves_correlated_selections_and_duplicate_outcomes():
    groups = [(("red", "kitchen"), ("blue", "garden")), ("same", "same")]
    assert list(combinations(groups)) == list(product(*groups))
    assert len(list(combinations(groups))) == 4


def test_ranked_choices_equal_exhaustive_small_reference():
    groups = [(0.2, 0.8), (0.4, 0.6), (0.1, 0.9)]
    actual = list(ranked_combinations(groups, weight=float))
    assert actual == sorted(product(*groups), key=prod, reverse=True)
    assert list(ranked_combinations([], weight=float)) == [()]
    assert list(ranked_combinations([[]], weight=float)) == []
    assert (
        len(list(islice(ranked_combinations([(0.4, 0.6)] * 20, weight=float), 3))) == 3
    )


def test_work_resume_returns_result_without_repeating_steps():
    visited = []

    def steps():
        for value in range(3):
            visited.append(value)
            yield
        return "done"

    work = Work(steps())
    assert not work.run(0)
    assert visited == []
    ticks = iter(range(20))
    assert not work.run(2, clock=lambda: next(ticks))
    assert visited == [0]
    assert work.run()
    assert visited == [0, 1, 2]
    assert work.result == "done"


def test_memory_retains_independent_changes_without_constructing_worlds(monkeypatch):
    from math import exp

    from slang_core.implementations.storage import ConceptHeap
    from slang_core.models.memory import Memory
    from slang_core.models.possibility._worldline import Worldline
    from slang_core.models.semantic import Concept

    concepts = {name: Concept(name) for name in ("object", "left", "right")}
    concepts.update({f"axis{i}": Concept(f"axis{i}") for i in range(20)})
    memory = Memory(ConceptHeap(concepts))
    original = Worldline.patch.func
    resolved = []

    def materialize(node):
        resolved.append(node)
        return original(node)

    from functools import cached_property

    prop = cached_property(materialize)
    prop.__set_name__(Worldline, "patch")
    monkeypatch.setattr(Worldline, "patch", prop)
    for i in range(20):
        memory.publish(
            [
                {("object", f"axis{i}"): "left"},
                {("object", f"axis{i}"): "right"},
            ]
        )
    assert resolved == []
    first, support = next(memory.parents())
    assert len(resolved) == 1
    assert len(first) == 20
    assert exp(support.log_weight) == pytest.approx(2**-20)


def test_factored_memory_equals_small_explicit_worlds():
    from slang_core.implementations.storage import ConceptHeap
    from slang_core.models.memory import Memory
    from slang_core.models.semantic import Concept

    concepts = {name: Concept(name) for name in ("object", "a", "b", "left", "right")}
    memory = Memory(ConceptHeap(concepts))
    memory.publish([{("object", "a"): "left"}, {("object", "a"): "right"}])
    before = memory.branches
    memory.publish([{("object", "b"): "left"}, {("object", "b"): "right"}])
    assert len(memory.branches) == 4
    assert {patch for patch, _ in memory.branches} == {
        frozenset((*patch, (("object", "b"), side)))
        for patch, _ in before
        for side in ("left", "right")
    }
    assert all(s.weight == 0.25 for _, s in memory.branches)


def test_numeric_outcomes_are_not_exhausted_to_compile_first_meaning():
    from slang_core.inference._semantic_compiler import _Compiler
    from slang_core.models.semantic import Concept, SemanticSpace, TurnProjections

    compiler = _Compiler(TurnProjections(SemanticSpace([Concept("x")])), choices={})
    visited = []

    def outcomes():
        for value in range(1000000):
            visited.append(value)
            yield value

    assert compiler.choose("choice", outcomes()) == 0
    assert visited == [0, 1]
    assert next(compiler.alternatives[0]) == {"choice": 1}
    assert visited == [0, 1]
    assert next(compiler.alternatives[0]) == {"choice": 2}
    assert visited == [0, 1, 2]
    # A later use with one outcome is not an alternative at this occurrence.
    compiler.choices["choice"] = 1
    assert compiler.choose("choice", iter((42,))) == 42


def test_ownership_projection_does_not_enumerate_value_worlds(monkeypatch):
    from slang_core.implementations.storage import ConceptHeap
    from slang_core.models.memory import Memory
    from slang_core.models.semantic import Concept

    concepts = {name: Concept(name) for name in ("object", "left", "right")}
    concepts.update({f"axis{i}": Concept(f"axis{i}") for i in range(20)})
    memory = Memory(ConceptHeap(concepts))
    for i in range(20):
        memory.publish(
            [
                {("object", f"axis{i}"): "left"},
                {("object", f"axis{i}"): "right"},
            ]
        )

    def forbidden():
        raise AssertionError("Full world product requested")

    monkeypatch.setattr(memory, "parents", forbidden)
    contexts = tuple(memory.ownership_contexts())
    assert len(contexts) == 1
    assert dict(contexts[0]) == {("object", f"axis{i}"): frozenset() for i in range(20)}
    assert len(tuple(memory.possible_changes())) == 40
    assert memory._branches is None


def test_ownership_projection_preserves_correlations_absence_and_parent_choices():
    from slang_core.implementations.storage import ConceptHeap
    from slang_core.models.memory import Memory, Parents, ownership_patch
    from slang_core.models.semantic import Concept

    names = ("object", "a", "b", "parent_a", "parent_b", "left", "right")
    memory = Memory(ConceptHeap({name: Concept(name) for name in names}))
    memory.publish(
        [
            {
                ("object", "a"): "left",
                ("object", "b"): None,
                ("object", Parents()): "parent_a",
            },
            {
                ("object", "a"): None,
                ("object", "b"): "right",
                ("object", Parents()): "parent_b",
            },
        ]
    )
    memory.publish([{("object", "a"): frozenset()}, {("object", "b"): "left"}])
    assert set(memory.ownership_contexts()) == {
        ownership_patch(patch) for patch, _ in memory.parents()
    }
    assert len(tuple(memory.parents())) == 4
