from dataclasses import dataclass

from ._output import OutputPolicy


@dataclass(frozen=True)
class InferencePolicy:
    semantic_levels: int = 2
    possibility_bins: int = 4
    beam_width: int = 24
    retrieval_limit: int = 256
    context_limit: int = 96
    window_size: int = 6
    max_output_tokens: int = 12
    output: OutputPolicy = OutputPolicy()
    cluster_threshold: float = 0.25
    grounding_threshold: float = 0.8
    distance_decay: float = 0.96
    feedback_iterations: int = 1
    feedback_weight: float = 0.5
    minimum_agreement: float = 0.7
    # Semantic depth at each successive temporal merge, excluding lexical leaves.
    temporal_projections: tuple[int, ...] | None = None

    @property
    def projection_depths(self) -> tuple[int, ...]:
        if self.temporal_projections is None:
            return tuple(range(self.semantic_levels + 1))
        return (0, *self.temporal_projections)

    def __post_init__(self) -> None:
        depths = self.projection_depths
        if any(
            not isinstance(b, int) or a > b or b > self.semantic_levels
            for a, b in zip(depths, depths[1:])
        ):
            raise ValueError("Temporal projections must be nondecreasing semantic depths")
        if (
            self.semantic_levels < 0 or self.possibility_bins < 2
            or min(
                self.beam_width, self.retrieval_limit, self.context_limit,
                self.window_size, self.max_output_tokens,
            ) < 1
        ):
            raise ValueError("Invalid inference resolution or limits")
        for value in (
            self.cluster_threshold,
            self.grounding_threshold, self.distance_decay,
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError("Similarity, thresholds and decay must be in (0, 1]")
        if self.feedback_iterations < 0:
            raise ValueError("Feedback iteration count must be nonnegative")
        if not 0.0 <= self.feedback_weight <= 1.0:
            raise ValueError("Feedback weight must be in [0, 1]")
        if not 0 <= self.minimum_agreement <= 1:
            raise ValueError("Invalid minimum agreement")
