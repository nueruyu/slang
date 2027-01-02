"""Resolve a concept's meaning in the caller's world."""

from typing import Protocol

from slang_core.models.semantic._composition import Composition
from slang_core.models.semantic._vector import SemanticVector


class MeaningResolver(Protocol):
    def resolve(
        self, concept: str | int
    ) -> tuple[str | Composition | SemanticVector, dict | None]: ...
