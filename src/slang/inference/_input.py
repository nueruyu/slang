from collections import defaultdict
from collections.abc import Sequence

from slang.memory import Context, DialogueSymbols

from ._policy import InferencePolicy
from ._result import InputIssue, InterpretationTrace
from ._temporal import _Cluster


class _Interpretations:
    """Compete patterns per sense, then compare senses at the selected resolution."""

    def __init__(self, context: Context, traces: Sequence[InterpretationTrace]) -> None:
        self._options: dict[int, dict[str, InterpretationTrace]] = defaultdict(dict)
        for trace in traces:
            options = self._options[trace.position]
            old = options.get(trace.concept_id)
            if old is None or trace.score > old.score:
                options[trace.concept_id] = trace

        self.strengths: dict[tuple[int, str], float] = {}
        for pos, options in self._options.items():
            best = max(item.score for item in options.values())
            if best <= 0 or len(options) == 1:
                continue
            for sense in context[pos]:
                key = sense.concept_id
                item = options[key]
                if item.fit.agreement is not None:
                    relative = max(0.0, item.score) / best
                    self.strengths[pos, key] = sense.prior * relative

    def issue(
        self, leaves: Sequence[_Cluster], context: Context, position: int,
        symbols: DialogueSymbols, policy: InferencePolicy,
    ) -> InputIssue | None:
        """Check a proposed empty response after search, only for the latest input."""
        if not position or not any(c.concept_id == symbols.output for c in context[position - 1]):
            return None
        first = position - 1
        while first and not any(c.concept_id in symbols.ids for c in context[first - 1]):
            first -= 1
        nodes = [node for node in leaves if first <= node.positions[0] < position - 1]
        ambiguous = None
        for node in nodes:
            pos = node.positions[0]
            options = self._options.get(pos)
            if not options:
                continue
            best = max(options.values(), key=lambda item: item.score)
            if best.score < -policy.conflict_threshold:
                return InputIssue(pos - first, "incompatible", best.axes, ())
            if best.score <= 0 or len(options) == 1:
                continue
            tied = _competing_senses(node, nodes, options, policy.ambiguity_ratio)
            if len(tied) > 1:
                ambiguous = InputIssue(pos - first, "ambiguous", best.axes, tied)
        return ambiguous


def _competing_senses(
    node: _Cluster, nodes: Sequence[_Cluster], options: dict[str, InterpretationTrace],
    ratio: float,
) -> tuple[str, ...]:
    # Only properties common to all interpretations of another observation
    # can independently break a tie. Do not count a word's own features.
    shared: set[str] = set()
    for other in nodes:
        if other is not node:
            shared.update(set.intersection(*[
                {a for a, v in o.vector.coordinates.items() if v > 0} for o in other.options
            ]))
    scores = {}
    for option in node.options:
        key = option.sources[0][1]
        if options[key].score > 0 and option.strength > 0:
            overlap = sum(option.vector.coordinates.get(a, 0) for a in sorted(shared))
            scores[key] = option.strength, overlap
    if not scores:
        return ()
    top, overlap = max(scores.values())
    return tuple(key for key, (score, common) in scores.items()
                 if score / top >= ratio and common == overlap)
