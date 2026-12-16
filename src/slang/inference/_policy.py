from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class InferencePolicy:
    semantic_levels: int = 2
    possibility_bins: int = 4
    beam_width: int = 24
    retrieval_limit: int = 256
    context_limit: int = 64
    window_size: int = 6
    max_output_tokens: int = 12
    min_similarity: float = 0.3
    ambiguity_margin: float = 1e-9
    cluster_threshold: float = 0.25
    grounding_threshold: float = 0.8
    distance_decay: float = 0.96
    feedback_iterations: int = 1
    feedback_weight: float = 0.5
    conflict_threshold: float = 0.0
    ambiguity_ratio: float = 1.0

    def __post_init__(self) -> None:
        if (
            self.semantic_levels < 1 or self.possibility_bins < 2
            or min(
                self.beam_width, self.retrieval_limit, self.context_limit,
                self.window_size, self.max_output_tokens,
            ) < 1
        ):
            raise ValueError("Invalid inference resolution or limits")
        for value in (
            self.min_similarity, self.cluster_threshold,
            self.grounding_threshold, self.distance_decay,
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError("Similarity, thresholds and decay must be in (0, 1]")
        if self.feedback_iterations < 0:
            raise ValueError("Feedback iteration count must be nonnegative")
        if not 0.0 <= self.feedback_weight <= 1.0:
            raise ValueError("Feedback weight must be in [0, 1]")
        if not 0 <= self.conflict_threshold <= 1 or not 0 < self.ambiguity_ratio <= 1:
            raise ValueError("Invalid conflict threshold or ambiguity ratio")
        if not isfinite(self.ambiguity_margin) or self.ambiguity_margin < 0.0:
            raise ValueError("Ambiguity margin must be finite and nonnegative")
