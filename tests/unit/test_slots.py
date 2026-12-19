import json

import pytest

from slang import load_vocabulary
from slang.inference.slots import Formation, Occurrence
from slang.semantic import Concept, SemanticSpace, SemanticVector, Shape, Slot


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
        shape=Shape(
            "binary",
            declared_slots=(Slot("before", "default"), Slot("after", "default")),
        ),
    )
    space = SemanticSpace([noun, axis, operator])
    targets = (Occurrence(0, noun), Occurrence(2, noun))
    binding = Formation(
        Occurrence(1, operator),
        tuple(Formation(t, (), noun.shape) for t in targets),
        operator.shape,
    )
    (effect,) = binding.contributions(space, exclude_roots=frozenset())
    assert effect.targets == targets
    assert (effect.axis, effect.weight) == ("property", 0.5)


def test_structural_inheritance_is_independent_of_semantic_projection():
    base = Shape("base", declared_slots=(Slot("after", "default"),))
    intermediate = Shape("subtype", parent=base)
    inherited = Shape("leaf", parent=intermediate)
    blocked = Shape("blocked", parent=base, declared_slots=())
    axis = Concept(
        "axis",
        SemanticVector({}),
        shape=Shape("other", declared_slots=(Slot("after", "default"),) * 3),
    )
    vector = SemanticVector({"axis": 1})
    a = Concept("a", vector, shape=inherited)
    b = Concept("b", vector, shape=blocked)
    space = SemanticSpace([a, b, axis])
    assert a.shape.slot_count == 1
    assert b.shape.slot_count == 0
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
    for section, data in [
        ("concepts", {"x": {"vector": {}, "shape": reference}}),
        ("lexicon", {}),
    ]:
        (tmp_path / section).mkdir()
        (tmp_path / section / "entries.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_vocabulary(tmp_path)


def test_zero_requirement_accepts_an_inactive_axis():
    slot = Slot("before", "noun", SemanticVector({"axis": 0}))
    assert slot.accepts_vector(SemanticVector({"axis": 0}))
    assert slot.accepts_vector(SemanticVector({}))
    assert not slot.accepts_vector(SemanticVector({"axis": 1}))
