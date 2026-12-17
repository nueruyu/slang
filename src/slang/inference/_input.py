from collections import defaultdict
from collections.abc import Sequence

from slang.memory import Context
from slang.scoring import ResolutionEvidence, interpretation_score, revised_strength

from ._policy import InferencePolicy
from ._result import InterpretationTrace, SenseTrace


class _Interpretations:
    """Combine patterns per resolution before comparing senses at each position."""

    def __init__(
        self,
        context: Context,
        traces: Sequence[InterpretationTrace],
        policy: InferencePolicy,
    ) -> None:
        grouped: dict[tuple[int, str], dict[int, list[InterpretationTrace]]] = defaultdict(dict)
        for trace in traces:
            # Unknown coordinates cannot displace evidence at another depth.
            # A measured mismatch still participates with its zero score.
            if trace.support > 0 and trace.fit.coverage:
                levels = grouped[trace.position, trace.concept_id]
                levels.setdefault(trace.depth, []).append(trace)

        self.senses: list[SenseTrace] = []
        by_position: dict[int, dict[str, float]] = defaultdict(dict)
        for (pos, key), patterns in grouped.items():
            evidence = tuple(
                ResolutionEvidence.combine(
                    depth, [(t.fit, t.support, t.importance) for t in traces_at_depth],
                )
                for depth, traces_at_depth in sorted(patterns.items())
            )
            score = interpretation_score(evidence)
            self.senses.append(SenseTrace(pos, key, evidence, score))
            by_position[pos][key] = score

        self.strengths: dict[tuple[int, str], float] = {}
        for pos, support in by_position.items():
            if len(support) < 2:
                continue
            best = max(support.values())
            for sense in context[pos]:
                key = sense.concept_id
                if key in support:
                    self.strengths[pos, key] = revised_strength(
                        sense.prior, support[key], best, policy.feedback_weight,
                    )
