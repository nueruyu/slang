"""Finalize execution through the same resumable evaluator used by adapters."""

from slang_core.inference._budget import SearchBudget
from slang_core.inference._reading_source import ReadingSource


def observe(state, observation, *, evaluation, budget=SearchBudget()):
    task = evaluation(
        state,
        (ReadingSource(state, observation.interpretations),),
        confidence=observation.confidence,
        observation_id=observation.id,
    )
    return task.finish(budget)
