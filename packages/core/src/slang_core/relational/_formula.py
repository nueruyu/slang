from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Formula:
    operation: str
    left: int | Formula | None = None
    right: int | Formula | None = None

    def __post_init__(self):
        if self.left is None:
            raise ValueError("Missing formula operand")
        if (self.operation == "not") != (self.right is None):
            raise ValueError("Invalid operator arity")
        if self.operation not in ("and", "add", "subtract", "not"):
            raise ValueError("Unknown semantic operation")
        for term in self.operands:
            if not isinstance(term, Formula) and (type(term) is not int or term < 0):
                raise ValueError("Expected a slot index or formula")

    def evaluate(self, lookup, negate, combine):
        def value(item):
            if isinstance(item, Formula):
                return item.evaluate(lookup, negate, combine)
            return lookup(item)

        left = value(self.left)
        if self.operation == "not":
            return negate(left)
        return combine(left, value(self.right), self.operation)

    @property
    def operands(self):
        if self.left is None:
            return ()
        return (self.left,) if self.right is None else (self.left, self.right)

    def inputs(self):
        for term in self.operands:
            if isinstance(term, Formula):
                yield from term.inputs()
            else:
                yield term
