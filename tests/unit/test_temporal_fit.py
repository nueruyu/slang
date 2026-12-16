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
