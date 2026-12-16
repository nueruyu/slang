import pytest

from slang.inference import ContinuationCandidate, OutputPolicy
from slang.semantics import SemanticVector


def _decision(policy: OutputPolicy, other: SemanticVector):
    shared = SemanticVector({"broad": 1})
    projections = {"a": (SemanticVector({"fine": 1}), shared), "b": (other, shared)}
    candidates = tuple(
        ContinuationCandidate(key, projections[key][0], score, score, 0, None)
        for key, score in (("a", 0.75), ("b", 0.25))
    )
    return policy.assess(candidates, projections, 1)


def test_disagreement_at_fine_resolution_survives_coarse_agreement() -> None:
    other = SemanticVector({"fine": 0})
    result = _decision(OutputPolicy(), other)
    assert result.rejection is None
    assert result.margin == 0.5
    assert result.levels[0].variance == 0.1875
    assert result.levels[1].variance == 0
    assert _decision(OutputPolicy(maximum_variance=0.1), other).rejection == "dispersed"


def test_undefined_properties_reduce_coverage_without_inventing_dispersion() -> None:
    result = _decision(OutputPolicy(minimum_coverage=0.8), SemanticVector({"other": 1}))
    assert result.rejection == "sparse"
    assert result.levels[0].coverage == 0.75
    assert result.levels[0].variance == 0
    assert result.levels[1].coverage == 1


def test_invalid_output_limits_fail_before_search() -> None:
    with pytest.raises(ValueError, match="variance"):
        OutputPolicy(maximum_variance=float("nan"))
    with pytest.raises(ValueError, match="coverage"):
        OutputPolicy(minimum_coverage=1.1)
