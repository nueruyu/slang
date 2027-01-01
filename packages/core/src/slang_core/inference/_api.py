"""Complete execution through the same resumable evaluator used by adapters."""

from ._reading_source import ReadingSource


def observe(state, observation, *, evaluation):
    task = evaluation(
        state,
        (ReadingSource(state, observation.interpretations),),
        confidence=observation.confidence,
        observation_id=observation.id,
    )
    try:
        return task.run(limit=0).execution
    finally:
        task.close()
