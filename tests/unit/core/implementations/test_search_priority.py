"""Priority changes work order without changing any world's weight."""

from math import log
from types import SimpleNamespace

from slang_core.implementations.search._schedule import Schedule
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference._concept_lookup import StoredConceptComparison
from slang_core.inference._parents import ParentSearch
from slang_core.inference._world_evaluation import WorldInference
from slang_core.models.memory import Memory
from slang_core.models.possibility import Support, Worldline
from slang_core.models.semantic import Concept


def test_current_input_feedback_combines_with_each_parent_priority():
    state = Memory(ConceptHeap({"item": Concept("item")}))
    path = Worldline(None, frozenset(), Support(log(0.9)))
    world = WorldInference(
        state,
        path,
        confidence=1,
        duplicate=False,
        fresh={},
        comparison=StoredConceptComparison,
        parent_search=ParentSearch,
    )
    assert world.log_weight == log(0.9)
    world.entry = SimpleNamespace(log_weight=log(0.1))
    assert world.log_weight == log(0.9) + log(0.1)
    assert world.path.support.log_weight == log(0.9)


def test_schedule_reorders_after_new_feedback_without_rescaling_results():
    first = SimpleNamespace(log_weight=log(0.9))
    second = SimpleNamespace(log_weight=log(0.5))
    visited = []

    def advance(name, priority):
        visited.append(name)
        priority.log_weight = log(0.1)
        yield
        visited.append(name)

    schedule = Schedule()
    schedule.add(advance("first", first), priority=first)
    schedule.add(advance("second", second), priority=second)
    list(schedule.steps())
    assert visited[:2] == ["first", "second"]
    assert first.log_weight == second.log_weight == log(0.1)
