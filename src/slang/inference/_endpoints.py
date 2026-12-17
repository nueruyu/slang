from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from slang.memory import Context
from slang.semantic import SemanticFit, SemanticVector
from slang.temporal import Observation, TemporalSequence, align


@dataclass(frozen=True, eq=False)
class _Endpoint:
    """Shared by pattern elements with identical projection depth and coordinates."""

    fits: dict[str, SemanticFit]
    outputs: dict[str, SemanticFit]


class _EndpointIndex:
    """Share exact fits by resolution and explicit coordinates."""

    def __init__(
        self,
        patterns: Sequence[TemporalSequence],
        projections: Mapping[str, tuple[SemanticVector, ...]],
        ids: Sequence[str],
        specificity: Mapping[str, float],
        controls: frozenset[str],
    ) -> None:
        self._endpoints: dict[tuple[str, int], _Endpoint] = {}
        self._patterns = patterns
        self._required: dict[str, set[int]] = defaultdict(set)
        eligible = set(ids)
        # Explicit zero coordinates are evidence too. Only disjoint axes can
        # safely be omitted before computing coverage.
        postings: dict[tuple[int, str], set[str]] = defaultdict(set)
        depths = {pattern.depth for pattern in patterns}
        for key, levels in projections.items():
            for depth in depths:
                for axis in levels[depth].coordinates:
                    postings[depth, axis].add(key)

        shared: dict[tuple[int, tuple[tuple[str, float], ...]], _Endpoint] = {}
        for pattern in patterns:
            depth = pattern.depth
            for i, element in enumerate(pattern.elements):
                slot = pattern.id, i
                coordinates = element.vector.coordinates
                signature = depth, tuple(sorted(coordinates.items()))
                if signature in shared:
                    self._endpoints[slot] = shared[signature]
                    continue
                keys = set().union(*(postings[depth, axis] for axis in coordinates))
                fits = {
                    key: SemanticFit.compare(
                        projections[key][depth], element.vector, specificity
                    )
                    for key in sorted(keys)
                }
                outputs = {
                    key: fit
                    for key, fit in fits.items()
                    if key in eligible and fit.score > 0
                }
                self._endpoints[slot] = shared[signature] = _Endpoint(fits, outputs)

        for (name, i), endpoint in self._endpoints.items():
            if any(
                key in endpoint.fits and endpoint.fits[key].score == 1
                for key in controls
            ):
                self._required[name].add(i)

    def alignments(
        self, context: Context, hole: int, controls: set[int], alternatives: Context
    ):
        """Different edge weights can reuse the same ordered node alignment."""
        cache = {}
        for pattern in self._patterns:
            key = pattern.node_signature
            if key not in cache:
                rows, focal = self._rows(pattern, context, hole, alternatives)
                # No placement can have a cue if every observation row is empty.
                if not any(rows):
                    cache[key] = ()
                    continue
                paths = align(
                    pattern,
                    rows,
                    hole,
                    len(context),
                    controls,
                    focal,
                    self._required.get(pattern.id, set()),
                )
                cache[key] = tuple((p, rows[p.index].get(p.position)) for p in paths)
            for path, actual in cache[key]:
                yield pattern, path, actual

    def output_groups(self, slots: Sequence[tuple[str, int]]):
        """Expand each endpoint once. Identical fits can share one immutable result."""
        by_endpoint = defaultdict(list)
        for i, slot in enumerate(slots):
            by_endpoint[self._endpoints[slot]].append(i)
        by_candidate = defaultdict(list)
        for group, endpoint in enumerate(by_endpoint):
            for key, fit in endpoint.outputs.items():
                by_candidate[key].append((group, fit))
        groups = defaultdict(list)
        for key, signature in by_candidate.items():
            groups[tuple(signature)].append(key)
        indices = tuple(by_endpoint.values())
        for signature, keys in groups.items():
            yield keys, [(i, fit) for group, fit in signature for i in indices[group]]

    def _rows(
        self,
        pattern: TemporalSequence,
        context: Context,
        hole: int,
        alternatives: Context,
    ):
        rows = []
        focal = []
        for i, element in enumerate(pattern.elements):
            fits = self._endpoints[pattern.id, i].fits
            row = {}
            for pos, choices in enumerate(context):
                if pos == hole or not choices:
                    continue
                (sense,) = choices
                if sense.concept_id in fits:
                    row[pos] = Observation(
                        pos, fits[sense.concept_id], sense.prior, element.importance
                    )
            rows.append(row)
            focal.append(
                {
                    pos
                    for pos, senses in enumerate(alternatives)
                    if len(senses) > 1
                    and pos not in row
                    and any(s.concept_id in fits for s in senses)
                }
            )
        return rows, focal
