import pytest

from slang.scoring import PatternEvidence, refine
from slang.semantic import (
    LocalSemanticSpace,
    SemanticFit,
    SemanticVector,
    match_rows,
    semantic_affinities,
)


def test_weighted_disagreement_is_distinct_from_low_information() -> None:
    weights = {"object": 0.1, "cat": 0.9}
    cat = SemanticVector({"object": 1, "cat": 1})
    other = SemanticVector({"object": 1, "cat": 0})
    it = SemanticVector({"object": 1})
    broad = SemanticFit.compare(cat, it, weights)
    exact = SemanticFit.compare(cat, cat, weights)
    assert broad.agreement == exact.agreement == 1
    assert broad.coverage == exact.coverage == 1
    assert broad.support == exact.support == 1
    assert broad.specificity < exact.specificity
    assert SemanticFit.compare(other, cat, weights).agreement == pytest.approx(0.1)
    local = LocalSemanticSpace.from_vectors([cat])
    scores = semantic_affinities(local.encode([cat]), local.encode([other]), local.relevance(weights))
    assert scores.item() == pytest.approx(2 * 0.1 / (1 + 0.1))


@pytest.mark.parametrize("weights", [{"a": 0.2, "b": 1.0}, {"a": 0.0, "b": 0.0}])
def test_batch_and_scalar_specificity_agree(weights: dict[str, float]) -> None:
    target = SemanticVector({"a": 1, "b": 1})
    rows = (target, SemanticVector({"a": 0, "b": 1}), SemanticVector({"a": 0.3}), SemanticVector({}))
    local = LocalSemanticSpace.from_vectors(rows)
    assert match_rows(local.encode(rows), local, target, weights) == pytest.approx(
        [SemanticFit.compare(row, target, weights).support for row in rows]
    )


def test_pattern_retains_cues_and_target_without_counting_link_specificity() -> None:
    broad = SemanticFit(1, 1, 0.1)
    specific = SemanticFit(1, 1, 1)
    structural = SemanticFit(1, 1)
    def score(cue: SemanticFit, target: SemanticFit) -> float:
        return PatternEvidence("pattern", cue, target, structural, 0.8, 0.5).score

    assert score(specific, specific) == pytest.approx(0.4)
    assert score(broad, specific) == score(specific, broad) == score(specific, specific)


def test_resolution_blend_respects_information_and_policy_endpoints() -> None:
    assert refine(1, 0, 0.5, 0.1, 0.9) == pytest.approx(0.1)
    assert refine(1, 0, 0.5, 0.9, 0.1) == pytest.approx(0.9)
    assert refine(1, 0, 0.3, 0, 0) == pytest.approx(0.7)
    assert refine(1, 0, 0, 0, 1) == 1
    assert refine(1, 0, 1, 1, 0) == 0


def test_unique_properties_reduce_shared_coverage_without_becoming_zero() -> None:
    chair = SemanticVector({"furniture": 1, "chair": 1})
    table = SemanticVector({"furniture": 1, "table": 1})
    weights = {"furniture": 0.2, "chair": 1, "table": 1}
    local = LocalSemanticSpace.from_vectors([chair, table])
    rows = local.encode([chair, table])
    similarity = semantic_affinities(rows, rows, local.relevance(weights))
    assert similarity[0, 1] == pytest.approx(2 * 0.2 / 2.4)
    assert similarity[1, 0] == similarity[0, 1]
    assert similarity[0, 0] == pytest.approx(1)
    assert SemanticFit.compare(chair, table, weights).agreement == 1


def test_unary_batch_support_has_the_same_agreement_as_scalar_matching() -> None:
    target = SemanticVector({"property": 0.5})
    rows = (target, SemanticVector({"property": 0}), SemanticVector({}))
    local = LocalSemanticSpace.from_vectors(rows)
    weights = {"property": 0.2}
    assert match_rows(local.encode(rows), local, target, weights) == pytest.approx(
        [SemanticFit.compare(row, target, weights).support for row in rows]
    )


def test_comparison_specificity_tracks_activation_symmetrically() -> None:
    left = SemanticVector({"a": 0.2, "b": 1, "missing": 1})
    right = SemanticVector({"a": 0, "b": 0.8})
    weights = {"a": 0.9, "b": 0.2, "missing": 1}
    for a, b in ((left, right), (right, left)):
        fit = SemanticFit.compare(a, b, weights)
        assert fit.specificity == pytest.approx(0.27)
        assert fit.agreement == pytest.approx(0.96)


def test_context_integration_weights_measured_levels_once() -> None:
    from slang.scoring import ContextFit, context_score

    broad = ContextFit(0.3, 1, 0.2)
    fine = ContextFit(0.9, 1, 0.9)
    missing = ContextFit()
    zero = ContextFit(0, 1, 0.9)
    assert context_score([(0.3, broad), (0.9, fine)]) == pytest.approx(0.87 / 1.1)
    assert context_score([(0.3, broad), (0, missing)]) == pytest.approx(0.3)
    assert context_score([(0.3, broad), (0, zero)]) == pytest.approx(0.06 / 1.1)
