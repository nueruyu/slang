import json
from pathlib import Path

import pytest

from slang import load_knowledge
from slang.semantics import SemanticVector


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _split_minimal_world(directory: Path) -> Path:
    source = (
        Path(__file__).resolve().parents[2] / "examples/minimal-world/knowledge.json"
    )
    knowledge = json.loads(source.read_text(encoding="utf-8"))
    for name in ("concepts", "lexicon"):
        entries = knowledge.pop(name)
        first, *rest = entries.items()
        _write(directory / name / "first.json", dict([first]))
        _write(directory / name / "nested/rest.json", dict(rest))
    _write(directory / "shapes.json", knowledge.pop("shapes"))
    if "composition_projection" in knowledge:
        _write(
            directory / "composition_projection.json",
            knowledge.pop("composition_projection"),
        )
    _write(directory / "knowledge.json", knowledge)
    return source


def test_directory_preserves_single_file_knowledge(tmp_path: Path) -> None:
    source = _split_minimal_world(tmp_path)
    reference = load_knowledge(source)
    actual = load_knowledge(tmp_path)

    assert actual.concepts == reference.concepts
    assert actual.lexicon.entries == reference.lexicon.entries
    assert actual.symbols == reference.symbols
    assert actual.unknown_response == reference.unknown_response
    assert actual.alignment_paths == reference.alignment_paths
    assert actual.composition_projection == reference.composition_projection


def test_duplicate_fragment_ids_are_rejected(tmp_path: Path) -> None:
    _split_minimal_world(tmp_path)
    path = tmp_path / "concepts/first.json"
    _write(tmp_path / "concepts/duplicate.json", json.loads(path.read_text()))

    with pytest.raises(ValueError, match="Duplicate IDs"):
        load_knowledge(tmp_path)


def test_duplicate_json_keys_are_rejected(tmp_path: Path) -> None:
    _split_minimal_world(tmp_path)
    path = tmp_path / "knowledge.json"
    path.write_text('{"unknown_response":"unknown","unknown_response":"other"}')

    with pytest.raises(ValueError, match="Duplicate JSON key: unknown_response"):
        load_knowledge(tmp_path)


def test_ordered_evidence_comes_from_weighted_slots(tmp_path: Path) -> None:
    _split_minimal_world(tmp_path)
    path = tmp_path / "shapes.json"
    shapes = json.loads(path.read_text())
    slots = [
        {"side": "after", "requires": {"physical_object": 1}, "importance": 0.25},
        {"side": "after", "requires": {"location": 1}, "weight": 0.6},
    ]
    shapes["sample"] = {"slots": slots}
    _write(path, shapes)
    _write(
        tmp_path / "concepts/sample.json", {"sample": {"vector": {}, "shape": "sample"}}
    )
    (sequence,) = (
        x for x in load_knowledge(tmp_path).alignment_paths if x.id == "sample"
    )
    assert [e.importance for e in sequence.elements] == [0.25, 1]
    assert sequence.links[0].weight == 0.6
    slots[1]["max_distance"] = 2
    _write(path, shapes)
    with pytest.raises(ValueError, match="Invalid slot"):
        load_knowledge(tmp_path)


def test_legacy_pattern_directory_is_not_silently_ignored(tmp_path: Path):
    _split_minimal_world(tmp_path)
    _write(tmp_path / "temporal/entries.json", [])
    with pytest.raises(ValueError, match="shape slots"):
        load_knowledge(tmp_path)


def test_optional_concept_specificity_is_loaded(tmp_path: Path) -> None:
    _split_minimal_world(tmp_path)
    path = tmp_path / "concepts/first.json"
    concepts = json.loads(path.read_text())
    key = next(iter(concepts))
    concepts[key]["specificity"] = 0
    _write(path, concepts)
    assert load_knowledge(tmp_path).space.concepts[key].specificity == 0


def test_lexical_concept_can_also_be_a_coordinate(tmp_path: Path) -> None:
    _split_minimal_world(tmp_path)
    _write(
        tmp_path / "concepts/subtype.json",
        {
            "toy": {"vector": {"ball": 0.75}},
            "toy_box": {"vector": {"toy": 1}},
        },
    )
    _write(tmp_path / "lexicon/subtype.json", {"toy": [{"concept": "toy", "prior": 1}]})

    knowledge = load_knowledge(tmp_path)
    assert knowledge.concepts is knowledge.space.concepts
    assert "toy" in knowledge.lexicon.concept_ids
    assert "toy_box" not in knowledge.lexicon.concept_ids
    toy = knowledge.concepts["toy"]
    assert knowledge.space.abstract(
        knowledge.concepts["toy_box"].vector
    ) == SemanticVector({"ball": 1.0})
    assert knowledge.space.abstract(toy.vector).coordinates == {
        key: 0.75
        for key, value in knowledge.concepts["ball"].vector.coordinates.items()
        if value > 0
    }


def test_legacy_fragments_use_the_same_registry_and_reject_collisions(
    tmp_path: Path,
) -> None:
    source = _split_minimal_world(tmp_path)
    reference = load_knowledge(source)
    entries = json.loads(source.read_text())["concepts"]
    observed = reference.lexicon.concept_ids | reference.symbols.ids
    axes = {key: item for key, item in entries.items() if key not in observed}
    vectors = {key: entries[key]["vector"] for key in observed}
    _write(tmp_path / "axes/legacy.json", axes)
    _write(tmp_path / "concepts/first.json", vectors)
    _write(tmp_path / "concepts/nested/rest.json", {})
    actual = load_knowledge(tmp_path)
    assert {k: c.vector for k, c in actual.concepts.items()} == {
        k: c.vector for k, c in reference.concepts.items()
    }

    _write(tmp_path / "axes/conflict.json", {"ball": {"vector": {}}})
    with pytest.raises(ValueError, match="Duplicate concept IDs.*ball"):
        load_knowledge(tmp_path)
