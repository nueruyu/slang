"""Finalize execution through the same resumable evaluator used by adapters."""

from ._budget import EvaluationBudget
from ._reading_source import ReadingSource


def observe(state, observation, *, evaluation, budget=EvaluationBudget()):
    task = evaluation(
        state,
        (ReadingSource(state, observation.interpretations),),
        confidence=observation.confidence,
        observation_id=observation.id,
    )
    return task.finish(budget)
