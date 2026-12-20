from slang_core.semantic import Concept, SemanticSpace, SemanticVector, membership


def test_weak_evidence_and_indirect_membership_are_visible():
    space = SemanticSpace(
        [
            Concept("property", SemanticVector({})),
            Concept("child", SemanticVector({"property": 1})),
            Concept("item", SemanticVector({"property": 0.25, "child": 0.75})),
        ]
    )
    levels = membership(space, "item", "property")
    assert levels == (0.25, 0.75)
    assert membership(space, "property", "child") == ()


def test_context_distinguishes_disjoint_features_from_missing_evidence():
    from slang_core.scoring import Comparison
    from slang_core.semantic import TurnProjections
    from slang_language import load_knowledge

    projections = TurnProjections(load_knowledge("datasets/spatial-world").space)
    axis = "typical_context"
    assert Comparison.compare(projections, "mouse_animal", "office", axis).affinity == 0
    assert Comparison.compare(projections, "mouse_device", "office", axis).affinity == 1
    assert Comparison.compare(projections, "red_noun", "office", axis) is None


def test_axis_projection_uses_only_the_chosen_branch_and_preserves_weights():
    from slang_core.semantic import branch_affinity

    space = SemanticSpace(
        [
            Concept("family", SemanticVector({})),
            Concept("feature", SemanticVector({"family": 1})),
            Concept("noise", SemanticVector({})),
            Concept("a", SemanticVector({"feature": 0.25, "noise": 1})),
            Concept("b", SemanticVector({"feature": 0.75})),
        ]
    )
    assert branch_affinity(space, "a", "b", "family") == 0.5
    assert branch_affinity(space, "a", "b", "noise") is None
    for key, concept in space.concepts.items():
        assert space.concept_levels(key) == space.abstraction_levels(concept.vector)


def test_specificity_changes_the_relative_weight_of_branch_features():
    from slang_core.semantic import branch_affinity

    space = SemanticSpace(
        [
            Concept("root", SemanticVector({})),
            Concept("shared", SemanticVector({"root": 1}), specificity=0.25),
            Concept("extra", SemanticVector({"root": 1}), specificity=0.75),
            Concept("a", SemanticVector({"shared": 1})),
            Concept("b", SemanticVector({"shared": 1, "extra": 1})),
        ]
    )
    assert branch_affinity(space, "a", "b", "root") == 0.4


def test_branch_includes_root_and_indirect_descendants():
    from slang_core.semantic import branch_affinity

    space = SemanticSpace(
        [
            Concept("root", SemanticVector({})),
            Concept("child", SemanticVector({"root": 1})),
            Concept("leaf", SemanticVector({"child": 1})),
            Concept("direct", SemanticVector({"root": 1})),
            Concept("indirect", SemanticVector({"leaf": 1})),
        ]
    )
    for key in ("direct", "indirect"):
        assert branch_affinity(space, key, key, "root") == 1.0


def test_log_score_deduplicates_a_shared_comparison_and_handles_opposing_observations():
    from math import exp, log

    import pytest
    from slang_core.common import log_sum_exp
    from slang_core.scoring import Comparison, log_score

    a = b = log(0.5)
    fact = Comparison("a", "x", "context", 1.0)
    for count in range(1, 4):
        a = log_score(a, (fact, fact), 1.0)
        b = log_score(b, (), 1.0)
        assert exp(a - log_sum_exp([a, b])) == pytest.approx(1 / (1 + exp(-count)))
    for _ in range(3):
        b = log_score(b, (Comparison("b", "y", "context", 1.0),), 1.0)
    assert a == b
    assert log_sum_exp([10000.0, 10000.0]) == pytest.approx(10000 + log(2))


def test_context_gain_marginalizes_exclusive_paths_for_one_address():
    from math import exp, log

    import pytest
    from slang_core.scoring import context_gain

    paths = [(log(0.1), 1.0), (log(0.3), 0.0)]
    expected = log((0.1 * exp(1) + 0.3) / 0.4)
    assert context_gain(paths) == pytest.approx(expected)
    assert context_gain(paths * 2) == pytest.approx(expected)
