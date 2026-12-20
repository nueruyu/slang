import json

import pytest
from slang_core.inference.slots import Formation, Occurrence
from slang_core.semantic import (
    Binding,
    Concept,
    SemanticSpace,
    SemanticVector,
    Shape,
    Slot,
)
from slang_language import load_vocabulary


@pytest.mark.parametrize("invalid", [True, -1, 1.5, "1"])
def test_slot_count_alone_is_invalid(invalid):
    with pytest.raises(ValueError, match="tuple of slots"):
        Shape("operator", declared_slots=invalid)


def test_inactive_axes_have_no_effect_and_repeated_occurrences_remain_distinct():
    noun = Concept("n", SemanticVector({}))
    axis = Concept("property", SemanticVector({}))
    operator = Concept(
        "r",
        SemanticVector({"property": 0.5, "n": 0}),
    )
    shape = Shape(
        "binary", declared_slots=(Slot("before", "default"), Slot("after", "default"))
    )
    assert operator.vector.coordinates == {axis.id: 0.5}
    binding = Formation(
        Occurrence(1, operator, Binding(shape)),
        tuple(Formation(Occurrence(i, noun), (), Shape("default")) for i in (0, 2)),
        shape,
    )
    assert binding.arguments[0] != binding.arguments[1]


def test_structural_inheritance_is_independent_of_semantic_projection():
    base = Shape("base", declared_slots=(Slot("after", "default"),))
    intermediate = Shape("subtype", parent=base)
    inherited = Shape("leaf", parent=intermediate)
    blocked = Shape("blocked", parent=base, declared_slots=())
    axis = Concept(
        "axis",
        SemanticVector({}),
    )
    vector = SemanticVector({"axis": 1})
    a = Concept("a", vector)
    b = Concept("b", vector)
    space = SemanticSpace([a, b, axis])
    assert inherited.slot_count == 1
    assert blocked.slot_count == 0
    assert space.project_concept("a", 1) == space.project_concept("b", 1) == vector


@pytest.mark.parametrize(
    ("shapes", "reference", "error"),
    [
        ({"a": {"parent": ["b", "c"]}}, "a", "single known parent"),
        ({"a": {"parent": "b"}}, "a", "single known parent"),
        ({"a": {"parent": "b"}, "b": {"parent": "a"}}, "a", "cycle"),
        ({"a": {}}, "missing", "single known shape"),
        ({"a": {}, "b": {}}, ["a", "b"], "single known shape"),
    ],
)
def test_invalid_shape_references_are_rejected(tmp_path, shapes, reference, error):
    (tmp_path / "shapes.json").write_text(json.dumps(shapes))
    (tmp_path / "bindings.json").write_text(json.dumps({"x": {"shape": reference}}))
    for section, data in [
        ("concepts", {"x": {"vector": {}}}),
        ("lexicon", {}),
    ]:
        (tmp_path / section).mkdir()
        (tmp_path / section / "entries.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_vocabulary(tmp_path)


def test_semantic_constraints_cannot_leak_into_grammar():
    with pytest.raises(TypeError):
        Slot("before", "noun", requires=SemanticVector({"axis": 0}))


def test_operation_is_validated_against_grammar_and_vocabulary():
    from slang_core.semantic import Operation, ResultKind

    shape = Shape("modifier", declared_slots=(Slot("after", "noun"),))
    with pytest.raises(ValueError, match="slot"):
        Operation(ResultKind.STATEMENT, 1, "property", action="assign").validate(
            shape, {"property"}
        )
    with pytest.raises(ValueError, match="axis"):
        Operation(ResultKind.QUERY, 0, "missing", action="read").validate(shape, set())
