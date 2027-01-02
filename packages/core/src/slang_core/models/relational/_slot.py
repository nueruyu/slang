from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from slang_core.models.relational._operation import Operation


@dataclass(frozen=True)
class Slot:
    relation: str
    shape: str
    optional: bool = False
    share_target: bool = False
    name: str = field(default="", compare=False)
    effect: Operation | None = None
    weights: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if any(not isfinite(v) or v <= 0 for _, v in self.weights):
            raise ValueError("Expected positive finite comparison importance")
        if not isinstance(self.relation, str) or not self.relation:
            raise ValueError("Expected a relation")
        if type(self.optional) is not bool or type(self.share_target) is not bool:
            raise ValueError("Expected boolean slot flags")
        if not self.shape:
            raise ValueError("Missing related shape")
