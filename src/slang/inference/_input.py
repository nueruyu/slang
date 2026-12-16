from collections import defaultdict
from collections.abc import Sequence

from slang.memory import Context
from slang.scoring import interpretation_support, revised_strength

from ._policy import InferencePolicy
from ._result import InterpretationTrace


class _Interpretations:
    """Compete patterns per sense, then compare senses at the selected resolution."""

    def __init__(
        self,
        context: Context,
        traces: Sequence[InterpretationTrace],
        policy: InferencePolicy,
    ) -> None:
        options_by_position: dict[int, dict[str, InterpretationTrace]] = defaultdict(dict)
        for trace in traces:
            if trace.support <= 0:
                continue
            options = options_by_position[trace.position]
            old = options.get(trace.concept_id)
            if old is None or (-trace.depth, trace.score) > (-old.depth, old.score):
                options[trace.concept_id] = trace

        self.strengths: dict[tuple[int, str], float] = {}
        for pos, options in options_by_position.items():
            support = {
                key: interpretation_support(item.score, item.surroundings)
                for key, item in options.items() if item.fit.coverage
            }
            if len(support) < 2:
                continue
            best = max(support.values())
            for sense in context[pos]:
                key = sense.concept_id
                if key in support:
                    self.strengths[pos, key] = revised_strength(
                        sense.prior, support[key], best, policy.feedback_weight,
                    )
