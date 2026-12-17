import json
from pathlib import Path

import pytest

from slang import load_knowledge
from slang.semantics import SemanticVector


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _split_minimal_world(directory: Path) -> Path:
    source = Path(__file__).resolve().parents[2] / "examples/minimal-world/knowledge.json"
    knowledge = json.loads(source.read_text(encoding="utf-8"))
    for name in ("concepts", "lexicon"):
        entries = knowledge.pop(name)
        first, *rest = entries.items()
        _write(directory / name / "first.json", dict([first]))
        _write(directory / name / "nested/rest.json", dict(rest))
    _write(directory / "temporal/entries.json", knowledge.pop("temporal_patterns"))
    if "composition_projection" in knowledge:
        _write(directory / "composition_projection.json", knowledge.pop("composition_projection"))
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
    assert actual.temporal_patterns == reference.temporal_patterns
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


def test_sequence_elements_load_and_validate_individually(tmp_path: Path) -> None:
    from slang.semantics import TemporalSequence

    _split_minimal_world(tmp_path)
    path = tmp_path / "temporal/sequence.json"
    pattern = {
        "id": "sample", "depth": 0,
        "edges": [{"weight": 0.6}],
        "nodes": [
            {"vector": {"physical_object": 1}, "weight": 0.25},
            {"vector": {"location": 1}},
        ],
    }
    _write(path, [pattern])
    sequence = load_knowledge(tmp_path).temporal_patterns[-1]
    assert isinstance(sequence, TemporalSequence)
    assert [e.importance for e in sequence.elements] == [0.25, 1]
    _write(path, [{**pattern, "edges": [{"weight": 0.6, "max_distance": 2}]}])
    with pytest.raises(ValueError, match="only weight"):
        load_knowledge(tmp_path)
    _write(path, [{**pattern, "before": {"location": 1}}])
    with pytest.raises(ValueError, match="Cannot mix"):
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
    _write(tmp_path / "concepts/subtype.json", {
        "toy": {"vector": {"ball": 0.75}},
        "toy_box": {"vector": {"toy": 1}},
    })
    _write(tmp_path / "lexicon/subtype.json", {"toy": [{"concept": "toy", "prior": 1}]})

    knowledge = load_knowledge(tmp_path)
    assert knowledge.concepts is knowledge.space.concepts
    assert "toy" in knowledge.lexicon.concept_ids
    assert "toy_box" not in knowledge.lexicon.concept_ids
    toy = knowledge.concepts["toy"]
    assert knowledge.space.abstract(knowledge.concepts["toy_box"].vector) == SemanticVector({"ball": 1.0})
    assert knowledge.space.abstract(toy.vector).coordinates == {
        key: 0.75 for key, value in knowledge.concepts["ball"].vector.coordinates.items()
        if value > 0
    }


def test_legacy_fragments_use_the_same_registry_and_reject_collisions(tmp_path: Path) -> None:
    source = _split_minimal_world(tmp_path)
    reference = load_knowledge(source)
    entries = json.loads(source.read_text())["concepts"]
    observed = reference.lexicon.concept_ids | reference.symbols.ids
    axes = {key: item for key, item in entries.items() if key not in observed}
    vectors = {key: entries[key]["vector"] for key in observed}
    _write(tmp_path / "axes/legacy.json", axes)
    _write(tmp_path / "concepts/first.json", vectors)
    _write(tmp_path / "concepts/nested/rest.json", {})
    assert load_knowledge(tmp_path).concepts == reference.concepts

    _write(tmp_path / "axes/conflict.json", {"ball": {"vector": {}}})
    with pytest.raises(ValueError, match="Duplicate concept IDs.*ball"):
        load_knowledge(tmp_path)
