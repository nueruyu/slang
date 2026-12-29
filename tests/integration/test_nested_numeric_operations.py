import json
import shutil

import pytest
from slang_language import Engine, load_knowledge


def configured(tmp_path, transform):
    root = tmp_path / "world"
    shutil.copytree("datasets/spatial-world", root)
    path = root / "core/shapes.json"
    rules = json.loads(path.read_text())
    rules["exclude"]["slots"]["predicate"]["effect"]["transform"] = transform
    path.write_text(json.dumps(rules))
    return Engine(load_knowledge(root))


def test_nested_transform_forks_and_scales_every_operand(tmp_path):
    engine = configured(tmp_path, ["union", "input", ["multiply", "input", -0.5]])
    readings = engine.interpret("not red cup")
    assert sorted(r.expression.coordinates["color_value"]["red"] for r in readings) == [
        -0.5,
        1,
    ]
    engine.interact("cup is not red")
    assert len(engine.memory.branches) == 2
    assert sorted(
        engine.memory.heap.field("cup", "color_value", p).coordinates["red"]
        for p, _ in engine.memory.worlds()
    ) == [-0.5, 1]


def test_nested_transform_keeps_each_result_after_other_operations(tmp_path):
    engine = configured(
        tmp_path, ["add", ["union", "input", ["multiply", "input", -1]], 2]
    )
    readings = engine.interpret("not red cup")
    assert sorted(r.expression.coordinates["color_value"]["red"] for r in readings) == [
        1,
        3,
    ]
    readings = engine.interpret("not not red cup")
    assert len(readings) == 4
    assert sorted(r.expression.coordinates["color_value"]["red"] for r in readings) == [
        -1,
        1,
        3,
        5,
    ]


def test_zero_operand_result_is_a_valid_construction(tmp_path):
    engine = configured(tmp_path, ["multiply", "input", 0])
    readings = engine.interpret("not red cup")
    assert len(readings) == 1
    assert readings[0].expression.coordinates == {"color_value": {}}


def test_numeric_data_survives_nested_transforms_and_memory(tmp_path):
    engine = configured(tmp_path, ["multiply", "input", -1])
    path = tmp_path / "world/language/en/concepts/modifiers.json"
    entries = json.loads(path.read_text())
    entries["red_property"]["attributes"]["color_value"] = {"red": 0.5}
    path.write_text(json.dumps(entries))
    engine = Engine(load_knowledge(tmp_path / "world"))
    for text, expected in (
        ("red cup", 0.5),
        ("not red cup", -0.5),
        ("not not red cup", 0.5),
    ):
        (reading,) = engine.interpret(text)
        assert reading.expression.coordinates["color_value"]["red"] == expected
    engine.interact("cup is not red")
    assert engine.memory.heap.field("cup", "color_value").coordinates == {"red": -0.5}


def test_packed_execution_preserves_nested_numeric_alternatives(tmp_path):
    from slang_core.inference import execute
    from slang_core.memory import ConceptHeap, Memory

    engine = configured(
        tmp_path, ["add", ["union", "input", ["multiply", "input", -1]], 2]
    )
    text = "light light cup is not not red"
    readings = engine.interpret(text)
    reference = Memory(ConceptHeap(engine.knowledge.concepts))
    expected = execute(reference, readings)
    actual = engine.infer(text).execution
    assert actual.committed == expected.committed
    assert sorted(w for _, w in engine.memory.worlds()) == pytest.approx(
        sorted(w for _, w in reference.worlds())
    )
    assert set(actual.readings) == set(readings)

    def fields(state):
        return sorted(
            sorted(
                state.heap.field(s, "color_value", local).coordinates.get("red", 0)
                for s in ("cup", *state.heap.instances("cup"))
            )
            for local, _ in state.worlds()
        )

    assert fields(engine.memory) == fields(reference)
