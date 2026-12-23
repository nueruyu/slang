"""Weighted choices. Equality of projections does not imply equality of evidence."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import exp
from types import MappingProxyType
from typing import Generic, TypeVar

from slang_core.common import log_sum_exp

from ._reference import ReferencePrior

__all__ = ["ReferencePrior", "Evidence", "Support", "Possibility", "group", "paths"]

T = TypeVar("T")


@dataclass(frozen=True)
class Evidence:
    affinities: tuple[float, ...]
    confidence: float = 1.0
    turn: int = 0
    gains: frozenset[tuple[str | int, float]] = frozenset()
    log_prior: float = 0.0


@dataclass(frozen=True)
class Support:
    """Relative mass and distinct evidence for paths sharing one patch."""

    log_weight: float = 0.0
    evidence: frozenset[Evidence] = frozenset()

    # Conditional paths for equal outcomes with different justifications.
    alternatives: tuple["Support", ...] = ()

    @property
    def weight(self) -> float:
        return exp(self.log_weight)

    def paths(self):
        if not self.alternatives:
            yield self
        for child in self.alternatives:
            yield replace(child, log_weight=self.log_weight + child.log_weight)

    def combine(self, other: "Support") -> "Support":
        if not self.alternatives and not other.alternatives:
            return Support(
                self.log_weight + other.log_weight, self.evidence | other.evidence
            )
        return _merge(a.combine(b) for a in self.paths() for b in other.paths())


@dataclass(frozen=True)
class Possibility(Generic[T]):
    value: T
    support: Support = Support()


def _merge(options: Iterable[Support]) -> Support:
    weights = defaultdict(list)
    for option in options:
        for path in option.paths():
            weights[path.evidence].append(path.log_weight)
    totals = {e: log_sum_exp(w) for e, w in weights.items()}
    if len(totals) == 1:
        evidence, total = next(iter(totals.items()))
        return Support(total, evidence)
    total = log_sum_exp(totals.values())
    return Support(
        total,
        frozenset().union(*totals),
        tuple(Support(w - total, e) for e, w in totals.items()),
    )


def group(options: Iterable[tuple[T, Support]]) -> Mapping[T, Support]:
    grouped = defaultdict(list)
    for value, support in options:
        grouped[value].append(support)
    if not grouped:
        return MappingProxyType({})
    merged = {key: _merge(items) for key, items in grouped.items()}
    scale = log_sum_exp(x.log_weight for x in merged.values())
    return MappingProxyType(
        {k: replace(v, log_weight=v.log_weight - scale) for k, v in merged.items()}
    )


def paths(options: Mapping[T, Support]):
    for value, support in options.items():
        for path in support.paths():
            yield Possibility(value, path)
