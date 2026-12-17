from collections import defaultdict
from collections.abc import Sequence

from slang.scoring import ResolutionEvidence, cue_shares, interpretation_score

from ._result import InterpretationTrace, SenseTrace


class _Interpretations:
    """Combine patterns per resolution before comparing senses at each position."""

    def __init__(self, traces: Sequence[InterpretationTrace]) -> None:
        grouped: dict[tuple[int, str], dict[int, list[InterpretationTrace]]] = (
            defaultdict(dict)
        )
        for trace in traces:
            # Unknown coordinates cannot displace evidence at another depth.
            # A measured mismatch still participates with its zero score.
            if trace.support > 0 and trace.fit.coverage:
                levels = grouped[trace.position, trace.concept_id]
                levels.setdefault(trace.depth, []).append(trace)

        self.senses: list[SenseTrace] = []
        for (pos, key), patterns in grouped.items():
            evidence = tuple(
                ResolutionEvidence.combine(
                    depth,
                    [
                        (t.fit, t.support, t.importance * t.completeness * share)
                        for t, share in zip(
                            traces_at_depth,
                            cue_shares([t.cue_positions for t in traces_at_depth]),
                            strict=True,
                        )
                    ],
                )
                for depth, traces_at_depth in sorted(patterns.items())
            )
            score = interpretation_score(evidence)
            self.senses.append(SenseTrace(pos, key, evidence, score))
