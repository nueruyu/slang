import json

import pytest
from slang_core.models.relational import Shape, Slot
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import Concept, SemanticSpace, SemanticVector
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
    assert operator.parent_links.coordinates == {axis.id: 0.5}
    binding = Formation(
        Occurrence(1, operator, shape),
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

    for section, data in [
        ("concepts", {"x": {"labels": []}}),
        ("lexicon", {"x": [{"concept": "x", "shape": reference}]}),
    ]:
        (tmp_path / section).mkdir()
        (tmp_path / section / "entries.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_vocabulary(tmp_path)


def test_semantic_constraints_cannot_leak_into_grammar():
    with pytest.raises(TypeError):
        Slot("before", "noun", requires=SemanticVector({"axis": 0}))


def test_operation_is_validated_against_grammar_and_vocabulary():
    from slang_core.models.relational import Operation, ResultKind

    shape = Shape("modifier", declared_slots=(Slot("after", "noun"),))
    with pytest.raises(ValueError, match="slot"):
        Operation(ResultKind.STATEMENT, 1, "property", action="input").validate(
            shape, {"property"}
        )
    with pytest.raises(ValueError, match="axis"):
        Operation(ResultKind.QUERY, 0, "missing", action="read").validate(shape, set())


def test_relation_effect_uses_named_slots_in_any_order():
    from slang_core.implementations.data import attach_effect

    structure = {
        "slots": {
            "object": {},
            "subject": {
                "effect": {
                    "result_kind": "statement",
                    "action": "input",
                    "attribute": "feature",
                    "operand": "object",
                }
            },
        }
    }
    shape = Shape(
        "pair",
        declared_slots=(
            Slot("above", "point", name="object"),
            Slot("below", "point", name="subject"),
        ),
    )
    compiled = attach_effect(shape, structure, {"feature"})
    assert compiled.slots[0].effect is None
    assert compiled.slots[1].effect.operand == 0
    assert compiled.slots[1].effect.target == 1
    structure["slots"]["subject"]["effect"]["operand"] = "child.object"
    with pytest.raises(ValueError, match="Unknown operand"):
        attach_effect(shape, structure, {"feature"})


def test_each_slot_can_update_its_own_target_without_linear_order():
    from slang_core.implementations.data import attach_effect
    from slang_core.inference import interpret
    from slang_core.models.relational import Shape, Slot
    from slang_core.models.relational._formation import Formation, Occurrence
    from slang_core.models.semantic import Concept, SemanticSpace

    space = SemanticSpace([Concept(n) for n in ("a", "b", "pair", "peer")])
    point = Shape("point")
    shape = Shape(
        "pair",
        declared_slots=tuple(Slot("adjacent", "point", name=n) for n in ("a", "b")),
    )
    rules = {
        "slots": {
            n: {
                "effect": {
                    "action": "input",
                    "result_kind": "statement",
                    "attribute": "peer",
                    "operand": other,
                }
            }
            for n, other in (("a", "b"), ("b", "a"))
        }
    }
    shape = attach_effect(shape, rules, set(space.concepts))
    args = tuple(
        Formation(Occurrence((x, 0), space.concepts[n], point), (), point)
        for x, n in enumerate(("a", "b"))
    )
    reading = interpret(
        Formation(Occurrence(None, space.concepts["pair"], shape), args, shape), space
    )
    assert reading.viable
    assert {(e.target, e.value) for e in reading.operations} == {("a", "b"), ("b", "a")}


def test_shared_target_waits_for_the_operands_preceding_it():
    from slang_language.implementations.parsing._chart import _TextFormation

    noun = Shape("noun")
    predicate = Shape(
        "predicate",
        declared_slots=(Slot("before", "noun"), Slot("after", "noun")),
        result=0,
    )
    modifier = Shape(
        "modifier",
        declared_slots=(
            Slot("after", "predicate", share_target=True),
            Slot("after", "noun"),
        ),
        result=1,
    )

    def make(key, shape):
        return _TextFormation(
            Occurrence(key, Concept(str(key)), shape), (None,) * shape.slot_count, shape
        )

    inner = make(1, predicate)
    outer = make(0, modifier).bind(0, inner)
    assert list(outer.openings("after")) == []
    ready = outer.replace_argument(0, inner.bind(1, make(2, noun)))
    assert [i for i, _ in ready.openings("after")] == [1]
