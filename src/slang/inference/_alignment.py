import numpy as np

from slang.semantics import symmetric_errors

from ._context import _ContextLevel
from ._policy import InferencePolicy


def _weights(level: _ContextLevel, decay: float) -> tuple[float, ...]:
    positions = decay ** np.arange(level.length - 1, -1, -1, dtype=np.float64)
    return tuple(float(positions[span.start:span.stop].sum()) for span in level.spans)


def context_similarity(
    query: _ContextLevel, reference: _ContextLevel, policy: InferencePolicy
) -> float:
    """Ordered, variable-length alignment using local masked matrix distances."""
    query_weights = _weights(query, policy.recency_decay)
    reference_weights = _weights(reference, policy.recency_decay)

    rows = np.concatenate([option.rows for option in query.options])
    costs = np.concatenate([option.costs for option in query.options])
    references = np.concatenate([option.rows for option in reference.options])
    # Observed reference concepts are unambiguous, including composed spans.
    errors = symmetric_errors(rows, references)
    errors = (1.0 - policy.prior_weight) * errors + policy.prior_weight * costs[:, None]
    starts = np.cumsum([0, *(len(option.rows) for option in query.options[:-1])])
    errors = np.minimum.reduceat(errors, starts, axis=0)

    # Weighted edit distance over the current temporal frontier. No exact
    # sentence length or predefined sequence of semantic types is required.
    gap = policy.gap_cost
    previous = np.concatenate(([0.0], np.cumsum(reference_weights) * gap))
    for i, left_weight in enumerate(query_weights):
        current = np.empty_like(previous)
        current[0] = previous[0] + gap * left_weight
        for j, right_weight in enumerate(reference_weights, start=1):
            match = (
                min(left_weight, right_weight) * errors[i, j - 1]
                + gap * abs(left_weight - right_weight)
            )
            current[j] = min(
                previous[j] + gap * left_weight,
                current[j - 1] + gap * right_weight,
                previous[j - 1] + match,
            )
        previous = current

    normalizer = max(sum(query_weights), sum(reference_weights))
    return float(np.clip(1.0 - previous[-1] / normalizer, 0.0, 1.0))
