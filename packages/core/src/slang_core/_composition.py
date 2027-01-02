from slang_core.implementations.execution._phase_work import InferenceWork
from slang_core.implementations.execution._work import Work
from slang_core.implementations.search._forest import FormationSearch, FormationStore
from slang_core.implementations.search._schedule import Schedule
from slang_core.implementations.search._source_cache import SourceCache
from slang_core.implementations.storage.cache._parents import CachedParentSearch
from slang_core.implementations.storage.cache._references import CachedConceptComparison
from slang_core.inference import Observation, SearchBudget
from slang_core.inference._api import observe as _observe
from slang_core.inference._formation_source import FormationSource as _FormationSource
from slang_core.inference._inference import Inference as _Inference
from slang_core.models.memory import Memory


class FormationSource(_FormationSource):
    """Compose the default storage and search strategies at the public boundary."""

    def __init__(
        self, memory, formations, *, store=FormationStore, search=FormationSearch
    ):
        super().__init__(memory, formations, store=store, search=search)


class Inference(_Inference):
    """Compose the default work scheduler at the public boundary."""

    def __init__(
        self, memory, sources, *, schedule=Schedule, confidence=1.0, observation_id=None
    ):
        super().__init__(
            memory,
            sources,
            schedule=schedule,
            streams=SourceCache,
            work=Work,
            phase_work=InferenceWork,
            comparison=CachedConceptComparison,
            parent_search=CachedParentSearch,
            confidence=confidence,
            observation_id=observation_id,
        )


def observe(state, observation, *, budget=SearchBudget()):
    return _observe(state, observation, evaluation=Inference, budget=budget)


def execute(
    state, readings, *, confidence=1.0, observation_id=None, budget=SearchBudget()
):
    return observe(
        state, Observation(readings, confidence, observation_id), budget=budget
    )


def new_memory(heap, **kwargs):
    return Memory(heap, **kwargs)
