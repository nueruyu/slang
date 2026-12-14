import json
from pathlib import Path

import pytest

from slang import load_knowledge


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _split_minimal_world(directory: Path) -> Path:
    source = Path(__file__).resolve().parents[2] / "examples/minimal-world/knowledge.json"
    knowledge = json.loads(source.read_text(encoding="utf-8"))
    for name in ("axes", "concepts", "lexicon"):
        entries = knowledge.pop(name)
        first, *rest = entries.items()
        _write(directory / name / "first.json", dict([first]))
        _write(directory / name / "nested/rest.json", dict(rest))
    for name in ("compositions", "background"):
        _write(directory / name / "entries.json", knowledge.pop(name))
    for name in ("evaluations", "scoring", "composition_projection"):
        _write(directory / f"{name}.json", knowledge.pop(name))
    _write(directory / "knowledge.json", knowledge)
    return source


def test_directory_preserves_single_file_knowledge(tmp_path: Path) -> None:
    source = _split_minimal_world(tmp_path)
    reference = load_knowledge(source)
    actual = load_knowledge(tmp_path)

    assert actual.space.axes == reference.space.axes
    assert actual.concepts == reference.concepts
    assert actual.lexicon.entries == reference.lexicon.entries
    assert actual.compositions == reference.compositions
    assert actual.evaluations == reference.evaluations
    assert actual.scoring == reference.scoring
    assert actual.background == reference.background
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
    path.write_text('{"unknown_predicate":"unknown","unknown_predicate":"other"}')

    with pytest.raises(ValueError, match="Duplicate JSON key: unknown_predicate"):
        load_knowledge(tmp_path)
