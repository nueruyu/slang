from ._answers import AnswerCandidate
from ._api import observe as _observe
from ._bound_operation import BoundOperation
from ._budget import EvaluationBudget
from ._choices import RelationalChoices, alternatives, child_choices, expand_choices
from ._evaluation import Evaluation as _Evaluation
from ._evaluation import EvaluationResult, WorldCandidate
from ._execution import (
    Execution,
    Observation,
)
from ._formation_source import FormationSource as _FormationSource
from ._interpretation import Interpretation, PreparedInterpretation
from ._operands import OperandRequirement
from ._operations import (
    accepts_target,
    compile_formation,
    interpret,
    interpret_all,
    iter_formation,
)
from ._optimization._forest import FormationSearch, FormationStore
from ._optimization._schedule import Schedule
from ._optimization._semantic_search import SemanticSearch
from ._possibilities import PossibilitySearch, PossibilityStore
from ._progress import EvaluationPhase, EvaluationSchedule
from ._reading_source import ReadingSource
from ._recognition import ConceptRecognition, weigh_interpretations
from ._relations import Relation, RelationEvaluator, apply_relation
from ._semantic_evaluator import SemanticEvaluator
from ._semantic_preview import SemanticPreview
from ._source import ObservationSource
from ._verification import VerificationCandidate

__all__ = [
    "EvaluationPhase",
    "EvaluationSchedule",
    "PossibilityStore",
    "PossibilitySearch",
    "SemanticEvaluator",
    "SemanticPreview",
    "SemanticSearch",
    "Relation",
    "RelationEvaluator",
    "apply_relation",
    "iter_formation",
    "AnswerCandidate",
    "VerificationCandidate",
    "Execution",
    "execute",
    "Observation",
    "observe",
    "BoundOperation",
    "Interpretation",
    "compile_formation",
    "accepts_target",
    "interpret",
    "interpret_all",
    "OperandRequirement",
    "ConceptRecognition",
    "weigh_interpretations",
    "Evaluation",
    "EvaluationBudget",
    "EvaluationResult",
    "WorldCandidate",
    "FormationSource",
    "ReadingSource",
    "ObservationSource",
    "PreparedInterpretation",
    "RelationalChoices",
    "alternatives",
    "child_choices",
    "expand_choices",
]


class FormationSource(_FormationSource):
    """Compose the default storage and search strategies at the public boundary."""

    def __init__(
        self, memory, formations, *, store=FormationStore, search=FormationSearch
    ):
        super().__init__(memory, formations, store=store, search=search)


class Evaluation(_Evaluation):
    """Compose the default work scheduler at the public boundary."""

    def __init__(
        self, memory, sources, *, schedule=Schedule, confidence=1.0, observation_id=None
    ):
        super().__init__(
            memory,
            sources,
            schedule=schedule,
            confidence=confidence,
            observation_id=observation_id,
        )


def observe(state, observation, *, budget=EvaluationBudget()):
    return _observe(state, observation, evaluation=Evaluation, budget=budget)


def execute(
    state, readings, *, confidence=1.0, observation_id=None, budget=EvaluationBudget()
):
    return observe(
        state, Observation(readings, confidence, observation_id), budget=budget
    )
