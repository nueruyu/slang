from slang_core.memory import Memory
from slang_core.semantic import TurnProjections

from ._answers import AnswerCandidate
from ._execution import Execution, Observation
from ._execution import observe as _observe
from ._operations import (
    Effect,
    Interpretation,
    accepts_target,
    compile_formation,
    interpret,
    interpret_all,
)
from ._optimization import cached_comparisons, compile_shared

__all__ = [
    "AnswerCandidate",
    "Execution",
    "execute",
    "Observation",
    "observe",
    "Effect",
    "Interpretation",
    "compile_formation",
    "compile_shared",
    "accepts_target",
    "interpret",
    "interpret_all",
]


def execute(
    state: Memory,
    readings: tuple[Interpretation, ...],
    *,
    confidence: float = 1.0,
    observation_id: str | None = None,
) -> Execution:
    observation = Observation(readings, confidence, observation_id)
    return observe(state, observation)


def observe(state: Memory, observation: Observation) -> Execution:
    return _observe(
        state, observation, cached_comparisons(TurnProjections(state.heap.space))
    )
