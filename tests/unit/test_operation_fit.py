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


def test_compatibility_preserves_competing_positive_evidence():
    from slang.scoring import compatible_readings

    assert compatible_readings([(0.1,), (0.9,), (0.0,), ()]) == (
        True,
        True,
        False,
        True,
    )
    assert compatible_readings([(0.0,), ()]) == (True, True)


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
