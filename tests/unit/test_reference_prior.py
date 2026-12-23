from math import exp, fsum

import pytest
from slang_core.possibility import ReferencePrior


def weights(*scores):
    return tuple(map(exp, ReferencePrior().log_weights(scores)))


@pytest.mark.parametrize("best, fresh", [(1, 0.05), (0.5, 0.5), (0, 0.95), (-1, 0.95)])
def test_count_cannot_change_the_fresh_mass(best, fresh):
    for scores in [(best,), (best,) * 100, (-1, best, -1)]:
        new, *known = weights(*scores)
        assert new == pytest.approx(fresh)
        assert fsum(known) == pytest.approx(1 - fresh)


def test_competition_preserves_signed_order_and_does_not_invent_candidates():
    assert weights() == (1,)
    new, neutral, negative = weights(0, -1)
    assert new == pytest.approx(0.95)
    assert neutral / negative == pytest.approx(exp(1))


def test_uncertainty_is_configurable():
    assert exp(ReferencePrior(0.1).log_weights((1,))[0]) == pytest.approx(0.1)
    for invalid in (0, -0.1, 0.51):
        with pytest.raises(ValueError):
            ReferencePrior(invalid)
