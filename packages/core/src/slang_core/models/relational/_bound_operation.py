"""An operation whose slots identify concrete operands and a target."""

from __future__ import annotations

from dataclasses import dataclass

from slang_core.models.common import Formula, formula, variables
from slang_core.models.semantic import Composition


@dataclass(frozen=True)
class BoundOperation:
    kind: Formula
    target: str | int | Composition | None
    attribute: str
    value: str | int | Composition | None = None

    def __post_init__(self):
        if self.kind != "read":
            object.__setattr__(self, "kind", formula(self.kind))

    @property
    def is_union(self):
        return (
            isinstance(self.kind, tuple)
            and self.kind[:2] == ("union", "current")
            and "current" not in variables(self.kind[2])
        )

    @property
    def calculated(self):
        return bool(variables(self.kind) & {"left", "right"})

    @property
    def key(self):
        return self.target, self.attribute
