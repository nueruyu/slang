from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Formula:
    operation: str
    left: int | Formula
    right: int | Formula

    def __post_init__(self):
        if self.operation not in ("and", "add", "subtract"):
            raise ValueError("Unknown semantic operation")
        for term in (self.left, self.right):
            if not isinstance(term, Formula) and (type(term) is not int or term < 0):
                raise ValueError("Expected a slot index or formula")

    def inputs(self):
        for term in (self.left, self.right):
            if isinstance(term, Formula):
                yield from term.inputs()
            else:
                yield term
