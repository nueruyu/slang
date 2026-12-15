from collections import defaultdict
from dataclasses import dataclass

from ._context import ContextStatistics
from ._examples import Example


@dataclass(frozen=True)
class Cue:
    position: int
    word: str
    importance: float


@dataclass(frozen=True)
class TemporalCluster:
    depth: int
    anchor: int
    axes: tuple[str, ...]
    cues: tuple[Cue, ...]

    def side(self, before: bool) -> list[Cue]:
        return [cue for cue in self.cues if (cue.position < self.anchor) == before]


def importance(evidence: dict[str, float]) -> float:
    """Raw definition overlap is an unweighted baseline only."""
    return max(evidence[name] for name in ("idf", "semantic", "relations", "examples"))


def cluster(
    stats: ContextStatistics, item: Example, depth: int, *, training: bool = False
) -> TemporalCluster:
    weights = {
        word: importance(
            stats.evidence(item.target, word, depth, exclude_current=training)
        )
        for word in item.context
    }
    return assemble(stats, item, depth, weights)


def assemble(
    stats: ContextStatistics, item: Example, depth: int, weights: dict[str, float]
) -> TemporalCluster:
    return TemporalCluster(
        depth,
        item.position,
        tuple(sorted(stats.project(item.target, depth))),
        tuple(
            Cue(pos, word, weights[word])
            for pos, word in enumerate(item.words)
            if weights.get(word, 0) > 0
        ),
    )


def _match(left: list[Cue], right: list[Cue]) -> float:
    """Maximum shared importance in order. Each occurrence can match at most once."""
    row = [0.0] * (len(right) + 1)
    for a in left:
        previous, row = row, [0.0]
        for j, b in enumerate(right):
            score = max(previous[j + 1], row[j])
            if a.word == b.word:
                score = max(score, previous[j] + min(a.importance, b.importance))
            row.append(score)
    return row[-1]


class ClusterIndex:
    def __init__(self):
        self._postings = defaultdict(list)
        self.count = 0

    def _keys(self, group: TemporalCluster):
        return {
            (group.depth, axis, cue.word) for axis in group.axes for cue in group.cues
        }

    def add(self, group: TemporalCluster) -> None:
        if not group.cues:
            return
        self.count += 1
        for key in self._keys(group):
            self._postings[key].append(group)

    def support(self, query: TemporalCluster) -> tuple[float, float]:
        """Compare order-sensitive and bag-of-words matches on identical candidates."""
        candidates = {
            g for key in self._keys(query) for g in self._postings.get(key, ())
        }
        ordered = unordered = 0.0
        query_bag = _bag(query)
        for saved in candidates:
            score = sum(
                _match(query.side(before), saved.side(before))
                for before in (True, False)
            )
            ordered = max(ordered, score)
            saved_bag = _bag(saved)
            common = sum(
                min(value, saved_bag.get(token, 0.0))
                for token, value in query_bag.items()
            )
            unordered = max(unordered, common)
        return ordered, unordered


def _bag(group: TemporalCluster) -> dict[tuple[str, int], float]:
    counts = defaultdict(int)
    bag = {}
    for cue in group.cues:
        counts[cue.word] += 1
        bag[cue.word, counts[cue.word]] = cue.importance
    return bag
