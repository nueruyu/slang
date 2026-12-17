from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite

from slang.semantic import SemanticVector, axis_statistics

from ._result import ContinuationCandidate, OutputDecision, OutputLevel, Prediction


@dataclass(frozen=True)
class OutputPolicy:
    """Decide whether to accept a ranked continuation without changing its scores."""

    min_similarity: float = 0.15
    ambiguity_margin: float = 1e-9
    minimum_coverage: float | None = None
    maximum_variance: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.min_similarity <= 1:
            raise ValueError("Minimum similarity must be in (0, 1]")
        if not isfinite(self.ambiguity_margin) or self.ambiguity_margin < 0:
            raise ValueError("Ambiguity margin must be finite and nonnegative")
        if self.minimum_coverage is not None and not 0 <= self.minimum_coverage <= 1:
            raise ValueError("Minimum coverage must be in [0, 1]")
        if self.maximum_variance is not None and not 0 <= self.maximum_variance <= 0.25:
            raise ValueError("Maximum variance must be in [0, 0.25]")

    def assess(
        self, candidates: Sequence[ContinuationCandidate],
        projections: Mapping[str, tuple[SemanticVector, ...]], levels: int,
    ) -> OutputDecision:
        if not candidates:
            return OutputDecision("empty")
        top = candidates[0]
        gap = top.score - candidates[1].score if len(candidates) > 1 else None
        summaries = []
        for depth in range(levels + 1):
            stats = axis_statistics(
                (projections[item.concept_id][depth], item.score) for item in candidates
            )
            axes = projections[top.concept_id][depth].coordinates
            # Missing values lower coverage. Never interpret them as measured zeros.
            coverage = sum(stats[a].coverage for a in axes) / len(axes) if axes else 0.0
            variance = max((v.variance for v in stats.values()), default=0.0)
            summaries.append(OutputLevel(depth, coverage, variance))
        reason = None
        if top.score < self.min_similarity:
            reason = "weak"
        elif gap is not None and gap <= self.ambiguity_margin:
            reason = "tie"
        elif self.minimum_coverage is not None and any(
            level.coverage < self.minimum_coverage for level in summaries
        ):
            reason = "sparse"
        elif self.maximum_variance is not None and any(
            level.variance > self.maximum_variance for level in summaries
        ):
            reason = "dispersed"
        return OutputDecision(reason, gap, tuple(summaries))

    def choose_assignment(self, results: tuple[Prediction, ...]) -> Prediction:
        # Only complete predictions compete. Never pool individual path components.
        ranked = sorted(results, key=lambda r: (
            -r.interpretation_support, -r.candidates[0].score if r.candidates else 0.0,
        ))
        first = ranked[0]
        decision = first.decision
        if first.selected:
            for other in ranked[1:]:
                if not other.candidates:
                    continue
                gap = first.interpretation_support - other.interpretation_support
                if not first.interpretation_support:
                    gap = first.selected.score - other.candidates[0].score
                if gap > self.ambiguity_margin:
                    break
                if other.selected is None or other.selected.concept_id != first.selected.concept_id:
                    decision = replace(decision, rejection="tie", margin=gap)
                    break
        return replace(first, decision=decision, alternatives=results)
