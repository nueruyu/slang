"""Find ordered alignments without enumerating every placement of edits."""

from collections.abc import Iterator, Sequence

from ._alignment import Alignment, AlignmentPath, Observation
from ._pattern import TemporalSequence


def _prefixes(
    pattern: TemporalSequence,
    rows: Sequence[dict[int, Observation]],
    positions: range,
    boundaries: set[int],
    reverse: bool,
    required: set[int],
) -> list[dict[int, AlignmentPath]]:
    """One edit frontier per node. Never skip a dialogue control or the prediction hole."""
    indices = range(len(rows))
    order = reversed(indices) if reverse else iter(indices)
    sides: list[dict[int, AlignmentPath]] = [{} for _ in rows]
    frontier = dict.fromkeys(positions, AlignmentPath())
    for i in order:
        sides[i] = frontier
        following = {}
        carry = None
        for pos in positions:
            if i not in required and pos in frontier:
                following[pos] = frontier[pos].omit(pattern.elements[i].importance)
            omitted = following.get(pos)
            if carry and (
                not omitted or not omitted.observations or carry.merit >= omitted.merit
            ):
                following[pos] = carry
            carry = carry.skip() if carry and pos not in boundaries else None
            if pos in rows[i] and pos in frontier:
                matched = frontier[pos].match(rows[i][pos])
                if carry is None or matched.merit >= carry.merit:
                    carry = matched
        frontier = following
    return sides


def align(
    pattern: TemporalSequence,
    rows: Sequence[dict[int, Observation]],
    hole: int,
    size: int,
    boundaries: set[int],
    alternatives: Sequence[set[int]],
    required: set[int],
) -> Iterator[Alignment]:
    positions = range(max(size, hole + 1))
    cuts = boundaries | {hole}
    left = _prefixes(pattern, rows, positions, cuts, False, required)
    right = _prefixes(pattern, rows, positions[::-1], cuts, True, required)
    for index, row in enumerate(rows):
        for pos in sorted(row.keys() | {hole} | alternatives[index]):
            if pos not in left[index] or pos not in right[index]:
                continue
            before, after = left[index][pos], right[index][pos]
            observations = before.observations + after.observations[::-1]
            if observations:
                yield Alignment(
                    index,
                    pos,
                    observations,
                    before.missing + after.missing,
                    before.noise + after.noise,
                )
