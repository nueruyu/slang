from slang.scoring import operation_fit
from slang.semantic import Concept, SemanticSpace, SemanticVector, membership


def test_weak_evidence_and_indirect_membership_are_visible():
    space = SemanticSpace([
        Concept("property", SemanticVector({})),
        Concept("child", SemanticVector({"property": 1})),
        Concept("item", SemanticVector({"property": 0.25, "child": 0.75})),
    ])
    levels = membership(space, "item", "property")
    assert levels == (0.25, 0.75)
    assert operation_fit([levels]) == 0.5
    assert operation_fit([levels, ()]) == 0
