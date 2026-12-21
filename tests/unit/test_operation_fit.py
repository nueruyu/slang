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
    broad = Comparison.compare(projections, "mouse_animal", "office", axis)
    narrow = Comparison.compare(projections, "mouse_device", "office", axis)
    assert broad.affinity == narrow.affinity == 1
    assert broad.contribution == 0
    assert narrow.contribution == 1 - projections.space.relative_scale(
        "context_office", axis
    )
    assert Comparison.compare(projections, "red", "office", axis) is None


def test_axis_projection_uses_only_the_chosen_branch_and_preserves_weights():
    from slang_core.semantic import TurnProjections, match_terms

    space = SemanticSpace(
        [
            Concept("family", SemanticVector({})),
            Concept("feature", SemanticVector({"family": 1})),
            Concept("noise", SemanticVector({})),
            Concept("a", SemanticVector({"feature": 0.25, "noise": 1})),
            Concept("b", SemanticVector({"feature": 0.75})),
        ]
    )
    assert match_terms(TurnProjections(space), "a", "b", "family").score == 1
    assert match_terms(TurnProjections(space), "a", "b", "noise").coverage == 0
    for key, concept in space.concepts.items():
        assert space.concept_levels(key) == space.abstraction_levels(
            concept.parent_links
        )


def test_requested_branch_features_follow_their_own_scale():
    from slang_core.semantic import TurnProjections, match_terms

    space = SemanticSpace(
        [
            Concept("root", SemanticVector({})),
            Concept("shared", SemanticVector({"root": 1}), scales={"root": 0.25}),
            Concept("extra", SemanticVector({"root": 1}), scales={"root": 0.75}),
            Concept("a", SemanticVector({"shared": 1})),
            Concept("b", SemanticVector({"shared": 1, "extra": 1})),
        ]
    )
    assert match_terms(TurnProjections(space), "a", "b", "root").score == 1
    assert (
        match_terms(TurnProjections(space), "b", "a", "root").contribution
        == (1 - 0.25) / 2
    )


def test_branch_includes_root_and_indirect_descendants():
    from slang_core.semantic import TurnProjections, match_terms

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
        assert match_terms(TurnProjections(space), key, key, "root").score == 1.0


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


def test_generic_connection_scores_nonverbal_inputs_and_respects_axis_importance():
    from slang_core.inference import interpret
    from slang_core.inference.slots import Formation, Occurrence
    from slang_core.relational import Shape, Slot
    from slang_core.scoring import log_score

    concepts = [
        Concept("feature"),
        Concept("detail", {"feature"}, scales={"feature": 0.5}),
        Concept("first", {"detail"}, scales={"detail": 0.2}),
        Concept("second", {"detail"}),
    ]
    space = SemanticSpace(concepts)
    point = Shape("point")
    child = Formation(Occurrence(1, concepts[3], point), (), point)

    def score(weights):
        pair = Shape(
            "pair", declared_slots=(Slot("adjacent", "point", weights=weights),)
        )
        node = Formation(Occurrence(0, concepts[2], pair), (child,), pair)
        reading = interpret(node, space)
        return log_score(0, reading.comparisons, 1)

    assert score(()) > 0
    assert score((("feature", 0.25),)) == 0.25 * 0.5
    assert score((("feature", 0.75),)) == 0.75 * 0.5
