import pytest

from slang.semantics import SemanticVector, TemporalFit


def test_signed_agreement_only_compares_explicit_expectations() -> None:
    expected = SemanticVector({"property": 1, "other": 1})
    assert TemporalFit.compare(SemanticVector({"property": 0}), expected) == TemporalFit(-1, 0.5)
    assert TemporalFit.compare(SemanticVector({"unrelated": 1}), expected) == TemporalFit(None, 0)
    assert TemporalFit.compare(SemanticVector({"property": 0.5}), expected) == TemporalFit(0.5, 0.5)
    assert TemporalFit.compare(expected, expected) == TemporalFit(1, 1)


def test_opposing_evidence_and_missing_evidence_have_distinct_coverage() -> None:
    cancel = TemporalFit.combine([(TemporalFit(1, 1), 1), (TemporalFit(-1, 1), 1)])
    missing = TemporalFit.combine([(TemporalFit(None, 0), 1)])
    assert cancel.score == missing.score == 0
    assert cancel == TemporalFit(0, 1)
    assert missing == TemporalFit(None, 0)


def test_importance_and_coverage_are_applied_once_across_levels() -> None:
    left = [(TemporalFit(1, 0.5), 1), (TemporalFit(None, 0), 1)]
    right = (TemporalFit(-1, 1), 0.25)
    grouped = TemporalFit.combine([(TemporalFit.combine(left), 2), right])
    assert grouped == TemporalFit.combine([*left, right])
    assert grouped.agreement == pytest.approx(1 / 3)
    assert grouped.coverage == pytest.approx(1 / 3)
    assert grouped.score == pytest.approx(1 / 9)


def test_partial_agreement_averages_known_axes_and_preserves_coverage() -> None:
    expected = SemanticVector({str(i): 1 for i in range(10)})
    actual = SemanticVector({str(i): float(i < 7) for i in range(10)})
    fit = TemporalFit.compare(actual, expected)
    assert fit.agreement == pytest.approx(0.4)
    assert fit.membership == pytest.approx(0.7)
    sparse = TemporalFit.compare(SemanticVector({"0": 1}), expected)
    assert sparse.agreement == 1
    assert sparse.membership == pytest.approx(0.1)
