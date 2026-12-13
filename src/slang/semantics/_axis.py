from dataclasses import dataclass

from ._vector import SemanticVector


@dataclass(frozen=True)
class Axis:
    id: str
    description: str
    vector: SemanticVector
