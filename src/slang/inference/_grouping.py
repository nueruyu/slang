from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

from slang.language import LexicalSense
from slang.semantics import SemanticVector


@dataclass(frozen=True)
class _ConceptGroup:
    members: tuple[LexicalSense, ...]
    vector: SemanticVector

    @property
    def prior(self) -> float:
        # Search for the best interpretation rather than the largest group.
        return max(sense.prior for sense in self.members)


def group_senses(
    senses: Sequence[LexicalSense],
    projections: Mapping[str, SemanticVector],
    bins: int,
) -> tuple[_ConceptGroup, ...]:
    """Group nearby projections in cells with identical known-coordinate masks."""
    cells: dict[tuple[tuple[str, int], ...], list[LexicalSense]] = {}
    for sense in senses:
        vector = projections[sense.concept_id]
        key = tuple(
            (axis, min(int(value * bins), bins - 1))
            for axis, value in sorted(vector.coordinates.items())
        )
        cells.setdefault(key, []).append(sense)

    return tuple(
        _ConceptGroup(
            tuple(members),
            SemanticVector(
                {
                    axis: fmean(
                        projections[sense.concept_id].coordinates[axis]
                        for sense in members
                    )
                    for axis, _ in key
                }
            ),
        )
        for key, members in cells.items()
    )
