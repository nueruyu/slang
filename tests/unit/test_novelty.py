from math import fsum, isnan

import pytest
from slang_core.possibility import Novelty


@pytest.mark.parametrize("count", [1, 2, 10, 100])
@pytest.mark.parametrize("fit", [0, 0.25, 1])
def test_existing_count_does_not_change_new_mass(count, fit):
    policy = Novelty(0.05)
    new, existing = policy.weights((fit,) * count)
    expected = (0.05 + 0.95 * (1 - fit)) / 1.05
    assert new == pytest.approx(expected)
    assert fsum(existing) == pytest.approx(1 - expected)
    assert new + fsum(existing) == pytest.approx(1)
    assert all(weight > 0 for weight in existing)


def test_maximum_not_sum_sets_new_mass():
    policy = Novelty()
    assert policy.weights((0.2, 0.8))[0] == policy.weights((0.8,))[0]
    new, existing = policy.weights((0.2, 0.8))
    assert existing[1] > existing[0]
    assert not isnan(new)
    assert policy.weights(()) == (1, ())


@pytest.mark.parametrize("floor", [0, 1, -1, float("nan"), float("inf")])
def test_invalid_novelty_is_rejected(floor):
    with pytest.raises(ValueError):
        Novelty(floor)


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_fitness_is_rejected(score):
    with pytest.raises(ValueError):
        Novelty().weights((score,))
