from dataclasses import dataclass
from math import isfinite

from ._lod_policy import LodSearchPolicy


@dataclass(frozen=True)
class MultiscaleSearchPolicy:
    lod: LodSearchPolicy = LodSearchPolicy(beam_width=8)
    background_limit: int = 16
    background_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.background_limit < 1:
            raise ValueError("Background limit must be positive")
        if not isfinite(self.background_weight) or self.background_weight < 0:
            raise ValueError("Background weight must be finite and nonnegative")
