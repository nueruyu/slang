from math import exp, fsum

import pytest
from slang_core.possibility import ConceptSelectionWeights


def weights(*scores):
    return tuple(map(exp, ConceptSelectionWeights().log_weights(scores)))


@pytest.mark.parametrize("best, fresh", [(1, 0.05), (0.5, 0.5), (0, 0.95), (-1, 0.95)])
def test_count_cannot_change_fresh_group_mass(best, fresh):
    for scores in [(best,), (best,) * 100, (-1, best, -1)]:
        new, *known = weights(*scores)
        assert new / (new + fsum(known)) == pytest.approx(fresh)
        assert fsum((new, *known)) == pytest.approx(1)


def test_competition_preserves_signed_order_and_does_not_invent_candidates():
    assert weights() == (1,)
    new, neutral, negative = weights(0, -1)
    assert new / (new + neutral + negative) == pytest.approx(0.95)
    assert neutral / negative == pytest.approx(exp(1))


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
