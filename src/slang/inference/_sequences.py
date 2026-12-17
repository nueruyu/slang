from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from slang.memory import Context
from slang.scoring import (
    PathFit,
    PathLengths,
    PatternEvidence,
    PatternPool,
    assess,
    pool_patterns,
    weighted_mean,
)
from slang.semantic import SemanticFit, SemanticVector
from slang.temporal import Alignment, Connections, TemporalSequence, distinct_patterns

from ._endpoints import _EndpointIndex
from ._result import ElementTrace, InterpretationTrace


@dataclass(frozen=True)
class _SequenceEvidence:
    completions: dict[str, PatternPool] = field(default_factory=dict)
    matches: dict[tuple[int, str], ElementTrace] = field(default_factory=dict)
    interpretations: list[InterpretationTrace] = field(default_factory=list)


@dataclass(frozen=True)
class _Completion:
    pattern: TemporalSequence
    path: Alignment
    fit: PathFit

    def evidence(
        self, target: SemanticFit, lengths: PathLengths, offset: int
    ) -> PatternEvidence:
        return PatternEvidence(
            self.pattern.id,
            self.fit.cues,
            target,
            self.fit.structure,
            self.fit.strength,
            self.fit.prior,
            tuple(offset + o.position for o in self.path.observations),
            self.fit.matched,
            lengths.indirect(self.path.positions, self.path.position),
            self.path.missing,
            self.path.noise,
        )


class _SequenceIndex:
    """Ground each path independently, then join paths on shared observations."""

    def __init__(
        self,
        patterns: Sequence[TemporalSequence],
        projections: Mapping[str, tuple[SemanticVector, ...]],
        ids: Sequence[str],
        minimum_agreement: float,
        specificity: Mapping[str, float],
        controls: frozenset[str] = frozenset(),
    ) -> None:
        self._minimum_agreement = minimum_agreement
        self._index = _EndpointIndex(
            distinct_patterns(tuple(patterns)), projections, ids, specificity, controls
        )

    def match(
        self,
        context: Context,
        hole: int,
        boundaries: tuple[int, ...] = (),
        alternatives: Context = (),
        *,
        offset: int = 0,
    ) -> _SequenceEvidence:
        graph = Connections()
        pending = []
        evidence = _SequenceEvidence()
        controls = set(boundaries)
        for pattern, path, actual in self._index.alignments(
            context, hole, controls, alternatives
        ):
            pos, index = path.position, path.index
            if path.missing and all(o.position in controls for o in path.observations):
                continue
            fit = assess(pattern, path)
            if pos == hole:
                if fit.cues.score >= self._minimum_agreement and fit.matched:
                    pending.append(_Completion(pattern, path, fit))
                continue
            (sense,) = context[pos]
            node = pattern.elements[index]
            target = actual.fit if actual else SemanticFit(None, 0)
            evidence.interpretations.append(
                InterpretationTrace(
                    pos,
                    sense.concept_id,
                    pattern.id,
                    index,
                    target,
                    pattern.depth,
                    SemanticFit.combine(
                        ((fit.structure, fit.mass), (target, node.importance))
                    ),
                    fit.support,
                    tuple(node.vector.coordinates),
                    fit.cues,
                    node.importance,
                    tuple(o.position for o in path.observations),
                    fit.completeness,
                )
            )
            # Record each complete occurrence once, at its final node.
            if (
                index == len(pattern.elements) - 1
                and not path.missing
                and target.score
                and all(o.fit.score for o in path.observations)
            ):
                graph.connect(path.positions, fit.support * target.score * sense.prior)
        evidence.matches.update(_observed_matches(evidence.interpretations))
        lengths = PathLengths.from_connections(graph)
        slots = [(c.pattern.id, c.path.index) for c in pending]
        for keys, targets in self._index.output_groups(slots):
            pool = pool_patterns(
                [pending[i].evidence(fit, lengths, offset) for i, fit in targets]
            )
            evidence.completions.update(dict.fromkeys(keys, pool))
        return evidence


def _observed_matches(
    traces: Sequence[InterpretationTrace],
) -> dict[tuple[int, str], ElementTrace]:
    groups = defaultdict(list)
    for trace in traces:
        if trace.score > 0:
            groups[trace.position, trace.concept_id].append(trace)
    matches = {}
    for key, group in groups.items():
        matches[key] = ElementTrace(
            *key,
            tuple((t.pattern, t.element) for t in group),
            weighted_mean([(t.score, t.fit.specificity) for t in group]),
            weighted_mean([(t.importance, t.score * t.completeness) for t in group]),
        )
    return matches
