from dataclasses import dataclass


@dataclass(frozen=True)
class LodSearchPolicy:
    """Controls approximate semantic group search, not the final score."""

    levels: int = 2
    bins: int = 4
    beam_width: int = 4

    def __post_init__(self) -> None:
        if self.levels < 1 or self.bins < 2 or self.beam_width < 1:
            raise ValueError(
                "LOD requires positive levels/beam width and at least two bins"
            )
