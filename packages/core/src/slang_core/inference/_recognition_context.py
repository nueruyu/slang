"""Contextual evidence supplied to concept recognition."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol

from slang_core.models.relational import Formation

if TYPE_CHECKING:
    from ._relations import RelationEvaluator


class RecognitionContext(Protocol):
    def recognition_candidates(self, extent) -> Iterator[Formation | None]: ...
    def requirements(self, evaluator: RelationEvaluator, group) -> Iterator: ...
