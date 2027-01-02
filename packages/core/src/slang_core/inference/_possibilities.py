"""Storage and exploration boundaries for relational possibilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from ._choices import RelationalChoices
from ._progress import EvaluationPhase
from .slots import Formation

if TYPE_CHECKING:
    from ._recognition import ConceptRecognition
    from ._relations import Relation, RelationEvaluator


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
        dependencies: Callable[[Formation], tuple[Formation | RelationalChoices, ...]],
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
    ) -> Iterator[Relation | EvaluationPhase]:
        """Yield weighted relations and work boundaries without compiling meanings."""
        ...
