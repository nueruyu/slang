"""Resolve a concept's meaning in the caller's world."""

from typing import Protocol

from ._composition import Composition
from ._vector import SemanticVector


class MeaningResolver(Protocol):
    def resolve(
        self, concept: str | int
    ) -> tuple[str | Composition | SemanticVector, dict | None]: ...
