import pytest
from slang_core.models.semantic import SemanticFit


def test_score_and_specificity_are_each_applied_once():
    fit = SemanticFit(0.375, 0.25)
    assert fit.contribution == 0.375 * 0.25


@pytest.mark.parametrize(
    "values", [(-0.01, 1), (1.1, 1), (1, -0.01), (1, 1.01), (float("nan"), 1)]
)
def test_invalid_fit_is_rejected(values):
    with pytest.raises(ValueError):
        SemanticFit(*values)
