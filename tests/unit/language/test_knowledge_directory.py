import json
from pathlib import Path

import pytest
from slang_core.models.semantic import SemanticVector
from slang_language import load_knowledge


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _split_minimal_world(directory: Path, source: Path) -> Path:
    knowledge = json.loads(source.read_text(encoding="utf-8"))
    for name in ("concepts", "lexicon"):
        entries = knowledge.pop(name)
        first, *rest = entries.items()
        _write(directory / name / "first.json", dict([first]))
        _write(directory / name / "nested/rest.json", dict(rest))
    for section in ("shapes", "structures"):
        _write(directory / f"{section}.json", knowledge.pop(section))
    _write(directory / "knowledge.json", knowledge)
    return source


def test_directory_preserves_single_file_knowledge(
    minimal_world_directory, tmp_path: Path
) -> None:
    source = _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    reference = load_knowledge(source)
    actual = load_knowledge(tmp_path)

    assert actual.concepts == reference.concepts
    assert actual.lexicon.entries == reference.lexicon.entries
    assert actual.bindings == reference.bindings
    assert actual.unknown_response == reference.unknown_response


def test_duplicate_fragment_ids_are_rejected(
    minimal_world_directory, tmp_path: Path
) -> None:
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    path = tmp_path / "concepts/first.json"
    _write(tmp_path / "concepts/duplicate.json", json.loads(path.read_text()))

    with pytest.raises(ValueError, match="Duplicate IDs"):
        load_knowledge(tmp_path)


def test_duplicate_json_keys_are_rejected(
    minimal_world_directory, tmp_path: Path
) -> None:
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    path = tmp_path / "knowledge.json"
    path.write_text('{"unknown_response":"unknown","unknown_response":"other"}')

    with pytest.raises(ValueError, match="Duplicate JSON key: unknown_response"):
        load_knowledge(tmp_path)


@pytest.mark.parametrize(
    "section", ["temporal", "axes", "composition_projection.json", "alignment.json"]
)
def test_obsolete_sections_are_rejected(minimal_world_directory, tmp_path, section):
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    _write(tmp_path / section, {})
    with pytest.raises(ValueError, match="Unsupported knowledge section"):
        load_knowledge(tmp_path)


def test_absolute_specificity_is_rejected(
    minimal_world_directory, tmp_path: Path
) -> None:
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    path = tmp_path / "concepts/first.json"
    concepts = json.loads(path.read_text())
    key = next(iter(concepts))
    concepts[key]["specificity"] = 0
    _write(path, concepts)
    with pytest.raises(ValueError, match="Unsupported fields"):
        load_knowledge(tmp_path)


def test_lexical_concept_can_also_be_a_coordinate(
    minimal_world_directory, tmp_path: Path
) -> None:
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    _write(
        tmp_path / "concepts/subtype.json",
        {
            "toy": {"labels": {"ball": 0.75}},
            "toy_box": {"labels": {"toy": 1}},
        },
    )
    _write(tmp_path / "lexicon/subtype.json", {"toy": [{"concept": "toy", "prior": 1}]})

    knowledge = load_knowledge(tmp_path)
    assert knowledge.concepts is knowledge.space.concepts
    assert "toy" in knowledge.lexicon.concept_ids
    assert "toy_box" not in knowledge.lexicon.concept_ids
    toy = knowledge.concepts["toy"]
    assert knowledge.space.abstract(
        knowledge.concepts["toy_box"].parent_links
    ) == SemanticVector({"ball": 1.0})
    assert knowledge.space.abstract(toy.parent_links).coordinates == {
        key: 0.75
        for key, value in knowledge.concepts["ball"].parent_links.coordinates.items()
        if value > 0
    }


def test_shape_must_be_assigned_through_a_binding(minimal_world_directory, tmp_path):
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    _write(tmp_path / "concepts/invalid.json", {"toy": {"labels": {}, "shape": "noun"}})
    with pytest.raises(ValueError, match="Unsupported fields"):
        load_knowledge(tmp_path)


def test_inherit_attribute_sets_through_multiple_labels(
    minimal_world_directory, tmp_path
):
    from slang_core.implementations.storage import ConceptHeap
    from slang_core.models.semantic import Composition

    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    _write(
        tmp_path / "concepts/roles.json",
        {
            "feature": {"labels": []},
            "first": {"labels": []},
            "second": {"labels": []},
            "third": {"labels": []},
            "shared": {"labels": [], "attributes": {"feature": ["first"]}},
            "one": {
                "labels": ["shared"],
                "attributes": {"feature": ["second", "second"]},
            },
            "two": {"labels": ["shared"], "attributes": {"feature": ["third"]}},
            "both": {"labels": ["one", "two"]},
        },
    )
    world = load_knowledge(tmp_path)
    heap = ConceptHeap(world.concepts)
    expected = {"first", "second", "third"}
    assert heap.read("both", "feature") == expected
    assert world.concepts["one"].attributes["feature"] == {"second": 1}
    assert world.concepts["both"].parent_links.coordinates == {"one": 1, "two": 1}
    with heap.temporary():
        subject = heap.compose(Composition(frozenset({"two", "one"})))
        assert heap.instances("one") == heap.instances("two") == (subject,)
        assert heap.read(subject, "feature") == expected
    assert heap.instances("one") == heap.instances("two") == ()


@pytest.mark.parametrize(
    "entry",
    [
        {"vector": {"ball": 0.75}},
        {"labels": [], "vector": {}},
        {"labels": ["missing"]},
        {"labels": [], "attributes": {"ball": ["missing"]}},
        {"labels": [], "attributes": {"missing": ["ball"]}},
        {"labels": [], "attributes": {"ball": "ball"}},
    ],
)
def test_invalid_label_data(minimal_world_directory, tmp_path, entry):
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    _write(tmp_path / "concepts/bad.json", {"invalid": entry})
    with pytest.raises(ValueError):
        load_knowledge(tmp_path)


@pytest.mark.parametrize("field", ["requires", "requires_source"])
def test_retired_semantic_gates_are_rejected(minimal_world_directory, tmp_path, field):
    _split_minimal_world(tmp_path, minimal_world_directory / "knowledge.json")
    path = tmp_path / "structures.json"
    rules = json.loads(path.read_text())
    rules["change"]["slots"]["path"]["effect"][field] = {"0": "object"}
    _write(path, rules)
    with pytest.raises(ValueError, match="Unknown operation fields"):
        load_knowledge(tmp_path)


@pytest.mark.parametrize(
    "dataset", ["datasets/spatial-world", "examples/minimal-world/knowledge.json"]
)
def test_bundled_vocabulary_has_calibrated_inheritance_edges(dataset):
    space = load_knowledge(dataset).space
    for key, concept in space.concepts.items():
        for parent in concept.labels:
            assert space.relative_scale(key, parent) is not None, (key, parent)


def test_language_concepts_cannot_override_shared_definitions(tmp_path):
    _write(tmp_path / "core/concepts/a.json", {"item": {"labels": []}})
    surface = tmp_path / "language/en"
    _write(surface / "concepts/b.json", {"item": {"labels": []}})
    _write(surface / "settings.json", {"unknown_response": "item"})
    _write(surface / "lexicon.json", {"item": [{"concept": "item"}]})
    with pytest.raises(ValueError, match="Duplicate IDs"):
        load_knowledge(tmp_path)
