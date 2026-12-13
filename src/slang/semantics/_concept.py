from dataclasses import dataclass

from ._vector import SemanticVector


@dataclass(frozen=True)
class Concept:
    id: str
    vector: SemanticVector
