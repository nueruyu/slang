from math import log2

import pytest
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
    # typical_context -> relation and relation -> world, communication
    base = -3 * log2(0.2)
    category, leaf = -log2(0.1), -log2(0.05)
    request = base + category + leaf
    assert broad.affinity == pytest.approx(base / request)
    assert narrow.affinity == pytest.approx((base + category) / request)
    assert broad.contribution == pytest.approx(base / (base + 2 * (category + leaf)))
    assert narrow.contribution == pytest.approx((base + category) / (request + leaf))
    assert Comparison.compare(projections, "red", "office", axis) is None


@pytest.mark.parametrize("scales", [{}, {"family": 0.5}])
def test_axis_projection_uses_only_the_chosen_branch_and_preserves_weights(scales):
    from slang_core.semantic import TurnProjections, match_terms

    space = SemanticSpace(
        [
            Concept("family", SemanticVector({})),
            Concept("feature", SemanticVector({"family": 1}), scales=scales),
            Concept("noise", SemanticVector({})),
            Concept("a", SemanticVector({"feature": 0.25, "noise": 1})),
            Concept("b", SemanticVector({"feature": 0.75})),
        ]
    )
    assert match_terms(TurnProjections(space), "a", "b", "family").score == 1
    assert match_terms(
        TurnProjections(space), "b", "a", "family"
    ).score == pytest.approx(1 / 3)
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
    assert match_terms(
        TurnProjections(space), "b", "a", "root"
    ).contribution == pytest.approx(2 / (2 - log2(0.75)))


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

    shared = 1 / (1 - log2(0.2))
    assert score(()) == pytest.approx(shared)
    assert score((("feature", 0.25),)) == pytest.approx(0.25 * shared)
    assert score((("feature", 0.75),)) == pytest.approx(0.75 * shared)
