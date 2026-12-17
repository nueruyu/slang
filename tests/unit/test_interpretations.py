import pytest

from slang.inference import InferencePolicy, InterpretationTrace
from slang.inference._input import _Interpretations
from slang.language import LexicalSense
from slang.scoring import ResolutionEvidence, interpretation_score
from slang.semantic import SemanticFit


def test_pooling_applies_importance_and_surrounding_support_once() -> None:
    match = SemanticFit(1, 1, 1)
    mismatch = SemanticFit(0, 1, 1)
    level = ResolutionEvidence.combine(0, [(match, 0.5, 1), (mismatch, 1, 0.25)])
    assert level.fit.agreement == pytest.approx(0.5 / (0.5 + 0.25))
    assert level.score == pytest.approx(0.5 / (1 + 0.25))


def test_missing_fine_evidence_cannot_hide_a_coarse_match_or_a_measured_zero() -> None:
    context = ((LexicalSense("a", 0.5), LexicalSense("b", 0.5)),)
    match = SemanticFit(1, 1, 1)
    missing = SemanticFit(None, 0)
    mismatch = SemanticFit(0, 1, 1)

    def trace(key: str, depth: int, fit: SemanticFit) -> InterpretationTrace:
        return InterpretationTrace(0, key, "test", 0, fit, depth, match, 1, ("axis",), match)

    traces = [trace("a", 0, missing), trace("a", 1, match),
              trace("b", 0, mismatch), trace("b", 1, match)]
    for ordered in (traces, traces[::-1]):
        result = _Interpretations(context, ordered, InferencePolicy())
        senses = {item.concept_id: item for item in result.senses}
        assert senses["a"].score == 1
        assert senses["b"].score == 0.5
        assert result.strengths[0, "a"] > result.strengths[0, "b"]


def test_pattern_count_does_not_multiply_the_weight_of_a_resolution() -> None:
    match = SemanticFit(1, 1, 1)
    fine = ResolutionEvidence.combine(0, [(match, 1, 1)])
    coarse = ResolutionEvidence.combine(1, [(SemanticFit(0, 1, 0.25), 1, 1)] * 4)
    assert interpretation_score([fine, coarse]) == pytest.approx(1 / 1.25)
