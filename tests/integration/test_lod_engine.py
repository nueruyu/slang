import json
from pathlib import Path

import pytest

from slang import Engine, Knowledge, load_knowledge
from slang.inference import LodSearchPolicy


def test_minimal_world_with_lod(knowledge: Knowledge) -> None:
    engine = Engine(knowledge, lod=LodSearchPolicy())

    assert engine.interact("ball where?").output == "unknown"
    engine.interact("ball move to a")
    engine.interact("ball move from a to b")
    turn = engine.interact("ball where?")
    assert turn.output == "ball at b"
    assert turn.inference.lod_levels
    assert not turn.inference.pruned


def test_relation_model_is_loaded_and_validated(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[2] / "examples/minimal-world/knowledge.json"
    data = json.loads(path.read_text())
    rule = next(rule for rule in data["compositions"] if rule["id"] == "movement_with_origin")
    rule["relations"] = [
        {"left_role": "origin", "right_role": "location", "axes": ["location"], "weight": 2.0}
    ]
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps(data))

    knowledge = load_knowledge(path)
    result = Engine(knowledge, lod=LodSearchPolicy()).interpret("ball move from a to b")
    assert result.selected is not None
    assert result.selected.score.relations[0].relation.weight == 2.0
    assert result.selected.score.relations[0].penalty == 0.0

    rule["relations"][0]["axes"] = ["nonexistent"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unknown semantic axes"):
        load_knowledge(path)
