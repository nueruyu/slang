from math import exp

import pytest
from slang_core.models.possibility import ConceptSelectionWeights


def weights(*scores):
    return tuple(map(exp, ConceptSelectionWeights().log_weights(scores)))


@pytest.mark.parametrize("best, fresh", [(1, 0.05), (0.5, 0.5), (0, 0.95), (-1, 0.95)])
def test_count_cannot_change_fresh_or_existing_raw_weight(best, fresh):
    for scores in [(best,), (best,) * 100, (-1, best, -1)]:
        new, *known = weights(*scores)
        assert new == pytest.approx(fresh)
        assert known[scores.index(best)] == pytest.approx(1 - fresh)


def test_nonpositive_matches_keep_the_uncertainty_floor():
    assert weights() == (1,)
    new, neutral, negative = weights(0, -1)
    assert (new, neutral, negative) == pytest.approx((0.95, 0.05, 0.05))


def test_uncertainty_is_configurable():
    fresh, existing = map(exp, ConceptSelectionWeights(0.1).log_weights((1,)))
    assert fresh / (fresh + existing) == pytest.approx(0.1)
    for invalid in (0, -0.1, 0.51):
        with pytest.raises(ValueError):
            ConceptSelectionWeights(invalid)


def test_neutral_split_preserves_total_parent_weight():
    a, b = 0.6, 0.4
    children = [a * w for w in weights(0.5)]
    assert children == pytest.approx([a / 2, a / 2])
    assert sum(children) == pytest.approx(a)
    assert sum(children) + b * weights()[0] == pytest.approx(1)
