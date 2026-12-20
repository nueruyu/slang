from slang.semantic import Concept, SemanticSpace, SemanticVector, membership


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
    from slang import load_knowledge
    from slang.scoring import Comparison
    from slang.semantic import TurnProjections

    projections = TurnProjections(load_knowledge("datasets/spatial-world").space)
    axis = "typical_context"
    assert Comparison.compare(projections, "mouse_animal", "office", axis).affinity == 0
    assert Comparison.compare(projections, "mouse_device", "office", axis).affinity == 1
    assert Comparison.compare(projections, "red_noun", "office", axis) is None


def test_axis_projection_uses_only_the_chosen_branch_and_preserves_weights():
    from slang.semantic import branch_affinity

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
    from slang.semantic import branch_affinity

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
    from slang.semantic import branch_affinity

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
