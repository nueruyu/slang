"""Complete execution through the same resumable evaluator used by adapters."""

from ._evaluation import Evaluation
from ._execution import Observation
from ._reading_source import ReadingSource


def observe(state, observation):
    task = Evaluation(
        state,
        (ReadingSource(state, observation.interpretations),),
        confidence=observation.confidence,
        observation_id=observation.id,
    )
    try:
        return task.run(limit=0).execution
    finally:
        task.close()


def execute(state, readings, *, confidence=1.0, observation_id=None):
    return observe(state, Observation(readings, confidence, observation_id))
