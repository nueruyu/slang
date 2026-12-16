from collections import defaultdict
from collections.abc import Sequence

from slang.memory import Context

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
        self._options: dict[int, dict[str, InterpretationTrace]] = defaultdict(dict)
        for trace in traces:
            if trace.support <= 0:
                continue
            options = self._options[trace.position]
            old = options.get(trace.concept_id)
            if old is None or (-trace.depth, trace.score) > (-old.depth, old.score):
                options[trace.concept_id] = trace

        self.strengths: dict[tuple[int, str], float] = {}
        for pos, options in self._options.items():
            best = max(item.score for item in options.values())
            if best <= 0 or len(options) == 1:
                continue
            for sense in context[pos]:
                key = sense.concept_id
                if key not in options:
                    continue
                item = options[key]
                if item.fit.agreement is not None:
                    relative = (1 + item.score) / (1 + best)
                    self.strengths[pos, key] = sense.prior * (
                        1 - policy.feedback_weight + policy.feedback_weight * relative
                    )
