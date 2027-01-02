"""Storage and exploration boundaries for relational possibilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING

from slang_core.inference._progress import InferencePhase
from slang_core.models.possibility._choices import RelationalChoices
from slang_core.models.relational._formation import Formation

if TYPE_CHECKING:
    from slang_core.inference._concept_recognition import ConceptRecognition
    from slang_core.inference._relation_evaluator import Relation, RelationEvaluator


class PossibilityStore(ABC):
    @property
    @abstractmethod
    def roots(self) -> tuple[Formation, ...]: ...

    @abstractmethod
    def variants(
        self, node: Formation | RelationalChoices
    ) -> tuple[Formation, ...]: ...

    @abstractmethod
    def operands(
        self,
        node: Formation | RelationalChoices,
        projection: type[RelationEvaluator],
    ) -> Iterator[Formation]:
        """Project only choices affecting operand identity and owned fields."""
        ...

    @abstractmethod
    def requirements(self, evaluator: RelationEvaluator, group) -> Iterator:
        """Yield requirements, with None work boundaries during their projection."""
        ...

    @abstractmethod
    def recognition_candidates(self, extent) -> Iterator[Formation | None]:
        """Retrieve concept interpretations of one input extent, independent of slots."""
        ...


class PossibilitySearch(ABC):
    @abstractmethod
    def explore(
        self, evaluator: RelationEvaluator, weights: ConceptRecognition
    ) -> Iterator[Relation | InferencePhase]:
        """Yield weighted relations and work boundaries without compiling meanings."""
        ...
