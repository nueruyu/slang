"""Memory addresses, fields and compact signed values."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias

from slang_core.models.common import Formula
from slang_core.models.semantic import SemanticVector

Address: TypeAlias = str | int


@dataclass(frozen=True)
class Calculation:
    """The operation and operand that produced a derived value."""

    kind: Formula
    operand: Address | None


Expected: TypeAlias = Address | Calculation | tuple[SemanticVector, ...] | None


@dataclass(frozen=True)
class Presence:
    """Existence of a retained address is branch-local."""


@dataclass(frozen=True)
class Parents:
    """A branch's inferred inheritance links, separate from observed fields."""


Axis: TypeAlias = Address | Presence | Parents
Attribute: TypeAlias = tuple[Address, Axis]


Values: TypeAlias = Address | frozenset[Address] | SemanticVector | None


def members(value: Values) -> frozenset[Address]:
    if isinstance(value, SemanticVector):
        return frozenset(value.coordinates)
    if isinstance(value, frozenset):
        return value
    return frozenset() if value is None else frozenset({value})


def _vector(value: Values) -> SemanticVector:
    if isinstance(value, SemanticVector):
        return value
    return SemanticVector(dict.fromkeys(members(value), 1))


def pack(values: Iterable[Address] | SemanticVector) -> Values:
    """Compact unit coordinates without changing signed magnitudes."""
    if isinstance(values, SemanticVector):
        values = values.sparse()
        if any(v != 1 for v in values.coordinates.values()):
            return values
        values = values.coordinates
    values = frozenset(values)
    if len(values) == 1:
        return next(iter(values))
    return values or None
