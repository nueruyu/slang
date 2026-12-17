"""Score an ordered match and pool overlapping support within one interpretation."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import fsum

from slang.semantic import SemanticFit
from slang.temporal import NOISE_COST, Alignment, Connections, TemporalSequence

from ._support import PatternEvidence, sequence_support, weighted_mean


@dataclass(frozen=True)
class PathFit:
    cues: SemanticFit
    structure: SemanticFit
    strength: float
    prior: float
    matched: int
    completeness: float
    mass: float

    @property
    def support(self) -> float:
        return sequence_support(self.strength, self.structure, self.prior)


def assess(pattern: TemporalSequence, alignment: Alignment) -> PathFit:
    """Leave out the focal node, including its prior, when measuring its surroundings."""
    observed = alignment.observations
    cues = SemanticFit.combine((o.fit, o.weight) for o in observed)
    mass = fsum(o.weight for o in observed)
    prior = weighted_mean([(o.prior, o.weight) for o in observed])
    strength = fsum(edge.weight for edge in pattern.links) / len(pattern.links)
    # Extra observations and omitted nodes have no measured semantic fit.
    # The actual evidence carries their cost through reduced coverage.
    coverage = mass / (mass + alignment.missing + NOISE_COST * alignment.noise)
    coverage *= mass / (mass + alignment.missing)
    links = SemanticFit(1, len(observed) / len(pattern.links))
    structure = SemanticFit.combine(((cues, mass), (links, len(pattern.links))))
    structure = replace(structure, coverage=structure.coverage * coverage)
    return PathFit(
        cues,
        structure,
        strength,
        prior,
        sum(o.fit.score > 0 for o in observed),
        coverage,
        mass + len(pattern.links),
    )


def cue_shares(paths: Sequence[tuple[int, ...]]) -> list[float]:
    """Split the evidence budget of each observed position between its users."""
    uses = Counter(pos for path in paths for pos in path)
    return [fsum(1 / uses[pos] for pos in path) if path else 1.0 for path in paths]


def _extensions(
    adjacency: dict[int, dict[int, list[float]]],
    reverse: bool,
) -> dict[int, float]:
    """Fold the continuation tree once per observed position, averaging sibling branches."""
    lengths: dict[int, float] = {}
    for pos in sorted(adjacency, reverse=reverse):
        branches = adjacency[pos]
        lengths[pos] = fsum(
            (fsum(weights) / len(weights)) * (1 + lengths.get(other, 0.0))
            for other, weights in branches.items()
        ) / len(branches)
    return lengths


@dataclass(frozen=True)
class PathLengths:
    before: dict[int, float]
    after: dict[int, float]

    @classmethod
    def from_connections(cls, graph: Connections) -> "PathLengths":
        return cls(
            _extensions(graph.incoming, False), _extensions(graph.outgoing, True)
        )

    def indirect(self, positions: tuple[int, ...], hole: int) -> float:
        first, last = positions[0], positions[-1]
        return (self.before.get(first, 0.0) if first != hole else 0.0) + (
            self.after.get(last, 0.0) if last != hole else 0.0
        )


@dataclass(frozen=True)
class PatternPool:
    contributions: tuple[PatternEvidence, ...]
    weights: tuple[float, ...]
    score: float

    @property
    def pattern(self) -> str:
        return " + ".join(dict.fromkeys(p.pattern for p in self.contributions))


def pool_patterns(items: Sequence[PatternEvidence]) -> PatternPool:
    """Share one vote per observed cue across all paths using it."""
    if len(items) == 1:
        return PatternPool(tuple(items), (1.0,), items[0].score)
    shares = cue_shares([item.positions for item in items])
    weights = [
        share * (item.cues.specificity + item.target.specificity) / 2 * item.score**2
        for item, share in zip(items, shares, strict=True)
    ]
    score = weighted_mean(
        [(item.score, w) for item, w in zip(items, weights, strict=True)]
    )
    return PatternPool(tuple(items), tuple(weights), score)
