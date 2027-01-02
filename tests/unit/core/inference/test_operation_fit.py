import pytest
from slang_core.models.semantic import (
    Concept,
    SemanticSpace,
    SemanticVector,
    membership,
)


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


def test_disjoint_context_features_are_orthogonal():
    from slang_core.models.semantic import Comparison, TurnProjections
    from slang_language import load_knowledge

    projections = TurnProjections(load_knowledge("datasets/spatial-world").space)
    axis = "typical_context"
    broad = Comparison.compare(projections, "mouse_animal", "office", axis)
    narrow = Comparison.compare(projections, "mouse_device", "office", axis)
    assert broad.affinity == broad.contribution == 0.5
    assert narrow.affinity == narrow.contribution == 1
    for subject in ("crane_machine", "crane_bird"):
        fit = Comparison.compare(projections, subject, "harbor", axis)
        assert fit.affinity == 1
    assert Comparison.compare(projections, "red", "office", axis) is None


@pytest.mark.parametrize("scales", [{}, {"family": 0.5}])
def test_axis_projection_uses_only_the_chosen_branch_and_preserves_weights(scales):
    from slang_core.models.semantic import TurnProjections, match_terms

    space = SemanticSpace(
        [
            Concept("family", SemanticVector({}), scale=scales.get("family")),
            Concept("feature", SemanticVector({"family": 1})),
            Concept("noise", SemanticVector({})),
            Concept("a", SemanticVector({"feature": 0.25, "noise": 1})),
            Concept("b", SemanticVector({"feature": 0.75})),
        ]
    )
    assert match_terms(TurnProjections(space), "a", "b", "family").score == 1
    assert match_terms(
        TurnProjections(space), "b", "a", "family"
    ).score == pytest.approx(2**-0.5)
    assert match_terms(TurnProjections(space), "a", "b", "noise").score == 0.5
    for key, concept in space.concepts.items():
        assert space.concept_levels(key) == space.abstraction_levels(
            concept.parent_links
        )


def test_requested_branch_features_follow_their_own_scale():
    from slang_core.models.semantic import TurnProjections, match_terms

    space = SemanticSpace(
        [
            Concept("root", SemanticVector({}), scale=0.25),
            Concept("shared", SemanticVector({"root": 1})),
            Concept("extra", SemanticVector({"root": 1})),
            Concept("a", SemanticVector({"shared": 1})),
            Concept("b", SemanticVector({"shared": 1, "extra": 1})),
        ]
    )
    assert match_terms(TurnProjections(space), "a", "b", "root").score == 1
    assert match_terms(TurnProjections(space), "b", "a", "root").contribution == 1


def test_branch_includes_root_and_indirect_descendants():
    from slang_core.models.semantic import TurnProjections, match_terms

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

    from slang_core.models.common import log_sum_exp
    from slang_core.models.possibility import log_score
    from slang_core.models.semantic import Comparison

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


def test_generic_connection_scores_nonverbal_inputs_and_respects_axis_importance():
    from slang_core.inference import interpret
    from slang_core.models.possibility import log_score
    from slang_core.models.relational import Shape, Slot
    from slang_core.models.relational._formation import Formation, Occurrence

    concepts = [
        Concept("feature", scale=0.5),
        Concept("detail", {"feature"}, scale=0.2),
        Concept("first", {"detail"}),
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

    shared = 0.2
    assert score(()) == pytest.approx(shared)
    assert score((("feature", 0.25),)) == pytest.approx(0.25 * shared)
    assert score((("feature", 0.75),)) == pytest.approx(0.75 * shared)
