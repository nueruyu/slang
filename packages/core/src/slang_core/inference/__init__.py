from ._answers import AnswerCandidate
from ._api import execute, observe
from ._bound_operation import BoundOperation
from ._budget import EvaluationBudget
from ._choices import RelationalChoices, alternatives, child_choices, expand_choices
from ._evaluation import Evaluation, EvaluationResult, WorldCandidate
from ._execution import (
    Execution,
    Observation,
)
from ._formation_source import FormationSource as _FormationSource
from ._interpretation import Interpretation, PreparedInterpretation
from ._operands import OperandRequirement, weigh_interpretations
from ._operations import (
    accepts_target,
    compile_formation,
    interpret,
    interpret_all,
    iter_formation,
)
from ._optimization._forest import FormationSearch, FormationStore
from ._possibilities import PossibilitySearch, PossibilityStore
from ._progress import EvaluationPhase
from ._reading_source import ReadingSource
from ._relations import Relation, RelationEvaluator, apply_relation
from ._semantic_evaluator import SemanticEvaluator
from ._source import ObservationSource

__all__ = [
    "EvaluationPhase",
    "PossibilityStore",
    "PossibilitySearch",
    "SemanticEvaluator",
    "Relation",
    "RelationEvaluator",
    "apply_relation",
    "iter_formation",
    "AnswerCandidate",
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
