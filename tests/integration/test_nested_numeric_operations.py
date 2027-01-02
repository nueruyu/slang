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


def test_nested_transform_forks_and_scales_every_operand(
    tmp_path, declared, execute_declared
):
    engine = configured(tmp_path, ["union", "input", ["multiply", "input", -0.5]])
    readings = declared(engine.interpret("not red cup"))
    assert sorted(r.expression.attributes["color_value"]["red"] for r in readings) == [
        -0.5,
        1,
    ]
    execute_declared(engine, "cup is not red")
    assert len(engine.memory.branches) == 2
    assert sorted(
        engine.memory.heap.field("cup", "color_value", p).coordinates["red"]
        for p, _ in engine.memory.worlds()
    ) == [-0.5, 1]


def test_nested_transform_keeps_each_result_after_other_operations(tmp_path, declared):
    engine = configured(
        tmp_path, ["add", ["union", "input", ["multiply", "input", -1]], 2]
    )
    readings = declared(engine.interpret("not red cup"))
    assert sorted(r.expression.attributes["color_value"]["red"] for r in readings) == [
        1,
        3,
    ]
    readings = declared(engine.interpret("not not red cup"))
    assert len(readings) == 4
    assert sorted(r.expression.attributes["color_value"]["red"] for r in readings) == [
        -1,
        1,
        3,
        5,
    ]


def test_zero_operand_result_is_a_valid_construction(tmp_path, declared):
    engine = configured(tmp_path, ["multiply", "input", 0])
    readings = declared(engine.interpret("not red cup"))
    assert len(readings) == 1
    assert readings[0].expression.attributes == {"color_value": {}}


def test_numeric_data_survives_nested_transforms_and_memory(
    tmp_path, declared, execute_declared
):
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
        (reading,) = declared(engine.interpret(text))
        assert reading.expression.attributes["color_value"]["red"] == expected
    execute_declared(engine, "cup is not red")
    assert engine.memory.heap.field("cup", "color_value").coordinates == {"red": -0.5}


def test_packed_execution_preserves_nested_numeric_alternatives(tmp_path, exhaustive):
    from slang_core import Inference
    from slang_core.inference import ReadingSource
    from slang_core.models.memory import Memory

    engine = configured(
        tmp_path, ["add", ["union", "input", ["multiply", "input", -1]], 2]
    )
    text = "cup is not red"
    readings = engine.interpret(text)
    reference = Memory(engine.memory.heap.snapshot())
    expected = exhaustive(Inference(reference, (ReadingSource(reference, readings),)))
    actual = exhaustive(engine.evaluate(text))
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
