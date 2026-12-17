from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain

from slang.semantic import SemanticFit

from ._pattern import TemporalSequence


@dataclass(frozen=True)
class AlignmentPath:
    support: float = 0.0
    parts: tuple[tuple[SemanticFit, float], ...] = ()
    prior_mass: float = 0.0


def align_side(
    pattern: TemporalSequence,
    rows: Sequence[dict[int, AlignmentPath]],
    hole: int,
    direction: int,
    boundaries: set[int],
    focal_positions: Sequence[Sequence[int]] = (),
) -> list[dict[int, AlignmentPath]]:
    """Align all other elements independently of the sense under evaluation."""
    scores = []
    limit = max((max(row, default=0) for row in rows), default=0)
    previous: dict[int, AlignmentPath] = {}
    for index, row in enumerate(rows):
        incoming = {}
        # A missing focal reading can have measurable surroundings. Only
        # positions in row may propagate a match to another element.
        extra = focal_positions[index] if focal_positions else ()
        for pos in chain(row, (hole,), extra):
            if not index:
                incoming[pos] = AlignmentPath()
                continue
            link = pattern.links[index - 1 if direction == 1 else -index]
            for gap in range(1, min(link.max_distance, max(hole, limit)) + 1):
                prev = pos - gap * direction
                if prev in previous and gap >= link.min_distance:
                    path = previous[prev]
                    if pos not in incoming or path.support > incoming[pos].support:
                        incoming[pos] = path
                if prev in boundaries:
                    break
        scores.append(incoming)
        previous = {
            pos: AlignmentPath(
                value.support + incoming[pos].support,
                incoming[pos].parts + value.parts,
                incoming[pos].prior_mass + value.prior_mass,
            )
            for pos, value in row.items()
            if pos in incoming
        }
    return scores
