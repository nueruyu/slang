import pytest
from slang_core.semantic import SemanticFit


def test_unknown_and_conflicting_evidence_remain_distinguishable():
    missing = SemanticFit(None, 0)
    conflict = SemanticFit(0, 1)
    assert missing.score == conflict.score == 0
    assert missing.agreement is None
    assert conflict.agreement == 0


def test_agreement_coverage_and_specificity_are_each_applied_once():
    fit = SemanticFit(0.75, 0.5, 0.25)
    assert fit.score == 0.75 * 0.5
    assert fit.contribution == fit.score * 0.25


@pytest.mark.parametrize(
    "values", [(None, 1, 1), (1, 0, 1), (-1, 1, 1), (1, 2, 1), (1, 1, 2)]
)
def test_invalid_fit_is_rejected(values):
    with pytest.raises(ValueError):
        SemanticFit(*values)
