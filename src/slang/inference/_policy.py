from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class InferencePolicy:
    semantic_levels: int = 2
    possibility_bins: int = 4
    beam_width: int = 24
    retrieval_limit: int = 256
    context_limit: int = 32
    max_output_tokens: int = 12
    min_similarity: float = 0.55
    ambiguity_margin: float = 1e-9
    gap_cost: float = 0.75
    recency_decay: float = 0.95
    prior_weight: float = 0.1

    def __post_init__(self) -> None:
        if (
            self.semantic_levels < 1 or self.possibility_bins < 2
            or min(
                self.beam_width, self.retrieval_limit,
                self.context_limit, self.max_output_tokens,
            ) < 1
        ):
            raise ValueError("Invalid inference resolution or limits")
        for value in (
            self.min_similarity, self.gap_cost, self.recency_decay, self.prior_weight,
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError("Similarity, gap, recency and prior weights must be in (0, 1]")
        if not isfinite(self.ambiguity_margin) or self.ambiguity_margin < 0.0:
            raise ValueError("Ambiguity margin must be finite and nonnegative")
