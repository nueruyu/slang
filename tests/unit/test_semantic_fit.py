import pytest
from slang_core.semantic import SemanticFit, SemanticVector


def test_agreement_only_compares_explicit_expectations() -> None:
    expected = SemanticVector({"property": 1, "other": 1})
    assert SemanticFit.compare(SemanticVector({"property": 0}), expected) == SemanticFit(0, 0.5)
    assert SemanticFit.compare(SemanticVector({"unrelated": 1}), expected) == SemanticFit(None, 0)
    assert SemanticFit.compare(SemanticVector({"property": 0.5}), expected) == SemanticFit(0.75, 0.5)
    assert SemanticFit.compare(expected, expected) == SemanticFit(1, 1)


def test_opposing_evidence_and_missing_evidence_have_distinct_coverage() -> None:
    cancel = SemanticFit.combine([(SemanticFit(1, 1), 1), (SemanticFit(0, 1), 1)])
    missing = SemanticFit.combine([(SemanticFit(None, 0), 1)])
    assert missing.score == 0
    assert cancel == SemanticFit(0.5, 1)
    assert missing == SemanticFit(None, 0)


def test_importance_and_coverage_are_applied_once_across_levels() -> None:
    left = [(SemanticFit(1, 0.5), 1), (SemanticFit(None, 0), 1)]
    right = (SemanticFit(0, 1), 0.25)
    grouped = SemanticFit.combine([(SemanticFit.combine(left), 2), right])
    assert grouped == SemanticFit.combine([*left, right])
    assert grouped.agreement == pytest.approx(2 / 3)
    assert grouped.coverage == pytest.approx(1 / 3)
    assert grouped.score == pytest.approx(2 / 9)


def test_partial_agreement_averages_known_axes_and_preserves_coverage() -> None:
    expected = SemanticVector({str(i): 1 for i in range(10)})
    actual = SemanticVector({str(i): float(i < 7) for i in range(10)})
    fit = SemanticFit.compare(actual, expected)
    assert fit.score == pytest.approx(0.7)
    sparse = SemanticFit.compare(SemanticVector({"0": 1}), expected)
    assert sparse.agreement == 1
    assert sparse.score == pytest.approx(0.1)


def test_specificity_is_independent_of_agreement_and_coverage() -> None:
    expected = SemanticVector({"broad": 1, "fine": 1})
    weights = {"broad": 0.1, "fine": 0.9}
    broad, fine = [
        SemanticFit.compare(SemanticVector({key: 1}), expected, weights) for key in weights
    ]
    assert broad.score == fine.score == 0.5
    assert SemanticFit.combine([(broad, 1), (fine, 3)]).specificity == pytest.approx(0.7)


def test_batch_and_single_semantic_matches_agree() -> None:
    from slang_core.semantic import LocalSemanticSpace, SemanticFit, match_rows

    target = SemanticVector({"a": 1, "b": 0.5})
    rows = (target, SemanticVector({"a": 0}), SemanticVector({"b": 1}), SemanticVector({"c": 1}))
    local = LocalSemanticSpace.from_vectors(rows)
    assert match_rows(local.encode(rows), local, target) == pytest.approx(
        [SemanticFit.compare(row, target).score for row in rows]
    )

