import json
from dataclasses import fields as dataclass_fields
from graphlib import TopologicalSorter
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from slang_core.semantic import (
    Binding,
    Concept,
    Operation,
    ResultKind,
    SemanticSpace,
    SemanticVector,
    Shape,
    Slot,
)

from ._knowledge import Knowledge
from .language import LexicalSense, Lexicon


class _ConceptData(TypedDict):
    description: NotRequired[str]
    specificity: NotRequired[float]
    vector: NotRequired[dict[str, float]]
    labels: NotRequired[list[str]]
    attributes: NotRequired[dict[str, list[str]]]


class _ShapeData(TypedDict):
    slots: NotRequired[list[dict]]
    result: NotRequired[str | int]
    parent: NotRequired[str]


class _SenseData(TypedDict):
    concept: str
    prior: float


class _VocabularyData(TypedDict):
    operations: NotRequired[dict]
    bindings: NotRequired[dict]
    shapes: NotRequired[dict[str, _ShapeData]]
    concepts: dict[str, _ConceptData]
    lexicon: dict[str, list[_SenseData]]


class _KnowledgeData(_VocabularyData):
    unknown_response: str
    question_marks: NotRequired[str]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> object:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _read_object(path: Path) -> dict[str, object]:
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _read_object_sections(directory: Path) -> dict[str, object]:
    result: dict[str, object] = {}
    paths = sorted(directory.rglob("*.json"))
    if not paths:
        raise ValueError(f"No knowledge fragments in {directory}")
    for path in paths:
        entries = _read_object(path)
        duplicates = result.keys() & entries.keys()
        if duplicates:
            raise ValueError(f"Duplicate IDs in {path}: {sorted(duplicates)}")
        result.update(entries)
    return result


def _read_vocabulary(directory: Path) -> dict[str, object]:
    core = directory / "core" if (directory / "core").exists() else directory
    if core != directory:
        directory = directory / "language/en"
    shapes = directory / "shapes.json"
    return {
        **{
            name: _read_object(directory / f"{name}.json")
            for name in ("bindings", "operations")
            if (directory / f"{name}.json").exists()
        },
        "shapes": _read_object(shapes) if shapes.exists() else {},
        "concepts": _read_object_sections(core / "concepts"),
        "lexicon": _read_object_sections(directory / "lexicon"),
    }


def _read_directory(directory: Path) -> dict[str, object]:
    for name in ("axes", "temporal", "alignment.json", "composition_projection.json"):
        if (directory / name).exists():
            raise ValueError(f"Unsupported knowledge section: {name}")
    surface = directory / "language/en" if (directory / "core").exists() else directory
    manifest = _read_object(surface / "knowledge.json")
    if "unknown_response" not in manifest or set(manifest) - {
        "unknown_response",
        "question_marks",
    }:
        raise ValueError("Directory manifest must define unknown_response")
    return {**manifest, **_read_vocabulary(directory)}


def _slot(raw: dict, entries: dict[str, _ShapeData]) -> Slot:
    if (
        not isinstance(raw, dict)
        or "side" not in raw
        or "shape" not in raw
        or raw.keys()
        - {
            "side",
            "shape",
            "optional",
            "share_target",
        }
    ):
        raise ValueError("Invalid slot definition")
    if "shape" in raw and (
        not isinstance(raw["shape"], str) or raw["shape"] not in entries
    ):
        raise ValueError("Unknown slot shape")
    return Slot(**raw)


def _shapes(entries: dict[str, _ShapeData]) -> dict[str, Shape]:
    if not isinstance(entries, dict):
        raise ValueError("Expected a shape dictionary")
    hierarchy = TopologicalSorter()
    for key, entry in entries.items():
        if not isinstance(entry, dict) or entry.keys() - {
            "parent",
            "slots",
            "result",
        }:
            raise ValueError(f"Invalid shape definition for {key}")
        hierarchy.add(key)
        if "parent" in entry:
            parent = entry["parent"]
            if not isinstance(parent, str) or parent not in entries:
                raise ValueError(f"Expected a single known parent shape for {key}")
            hierarchy.add(key, parent)

    shapes: dict[str, Shape] = {}
    for key in hierarchy.static_order():
        entry = entries[key]
        parent_shape = shapes[entry["parent"]] if "parent" in entry else None
        slots = entry.get("slots")
        if "slots" in entry and not isinstance(slots, list):
            raise ValueError("Expected a list of slots")
        result = entry.get("result")
        if isinstance(result, str) and result not in entries:
            raise ValueError(f"Unknown result shape {result}")
        shapes[key] = Shape(
            key,
            parent_shape,
            tuple(_slot(slot, entries) for slot in slots)
            if slots is not None
            else None,
            result,
        )
    return shapes


def _concept(key: str, entry: _ConceptData) -> Concept:
    if not isinstance(entry, dict) or ("labels" in entry) == ("vector" in entry):
        raise ValueError(f"Expected labels or a legacy vector for {key}")
    if entry.keys() - {"vector", "labels", "attributes", "description", "specificity"}:
        raise ValueError(f"Unsupported fields for concept {key}")

    def references(items):
        if not isinstance(items, list) or not all(
            isinstance(x, str) and x for x in items
        ):
            raise ValueError(f"Expected concept IDs for {key}")
        return frozenset(items)

    attributes = entry.get("attributes", {})
    if not isinstance(attributes, dict):
        raise ValueError(f"Expected attributes for {key}")
    if "vector" in entry and not isinstance(entry["vector"], dict):
        raise ValueError(f"Expected a vector for concept {key}")
    return Concept(
        key,
        references(entry["labels"])
        if "labels" in entry
        else SemanticVector(entry["vector"]),
        attributes={axis: references(values) for axis, values in attributes.items()},
        description=entry.get("description", ""),
        specificity=entry.get("specificity"),
    )


def _bindings(data: _VocabularyData, shapes: dict[str, Shape]) -> dict[str, Binding]:
    operations = {}
    allowed = {field.name for field in dataclass_fields(Operation)}
    for name, entry in data.get("operations", {}).items():
        fields = dict(entry)
        if fields.keys() - allowed:
            raise ValueError(f"Unknown operation fields for {name}")
        fields["result_kind"] = ResultKind(fields.get("result_kind"))
        mapping = fields.get("transforms", {})
        if not isinstance(mapping, dict):
            raise ValueError(f"Expected an action mapping for {name}")
        fields["transforms"] = tuple(mapping.items())
        moods = fields.get("result_by_mood", {})
        if not isinstance(moods, dict):
            raise ValueError(f"Expected a mood mapping for {name}")
        fields["result_by_mood"] = tuple(
            (mood, ResultKind(result)) for mood, result in moods.items()
        )
        operations[name] = Operation(**fields)
    result = {}
    entries = data.get("bindings", {})
    axes = set(data["concepts"])
    for key, entry in entries.items():
        name = entry.get("shape")
        if key not in axes or entry.keys() - {"shape", "operation", "implicit"}:
            raise ValueError(f"Invalid binding {key}")
        if not isinstance(name, str) or name not in shapes:
            raise ValueError(f"Expected a single known shape for concept {key}")
        operation = None
        if "operation" in entry:
            if entry["operation"] not in operations:
                raise ValueError("Unknown operation")
            operation = operations[entry["operation"]]
            operation.validate(shapes[name], axes)
        result[key] = Binding(
            shapes[name], operation, implicit=entry.get("implicit", False)
        )
    return result


def _vocabulary(
    data: _VocabularyData,
) -> tuple[SemanticSpace, Lexicon, dict[str, Binding]]:
    shapes = _shapes(data.get("shapes", {}))
    space = SemanticSpace(
        [_concept(key, entry) for key, entry in data["concepts"].items()],
        shapes=tuple(shapes.values()),
    )
    lexicon = Lexicon(
        {
            word: tuple(LexicalSense(s["concept"], s["prior"]) for s in senses)
            for word, senses in data["lexicon"].items()
        }
    )
    return space, lexicon, _bindings(data, shapes)


def load_vocabulary(path: str | Path) -> tuple[SemanticSpace, Lexicon]:
    """Load concept and word fragments without requiring a dialogue configuration."""
    directory = Path(path)
    space, lexicon, bindings = _vocabulary(
        cast(_VocabularyData, _read_vocabulary(directory))
    )
    if lexicon.concept_ids - space.concepts.keys():
        raise ValueError("Lexicon references unknown concepts")
    return space, lexicon


def load_knowledge(path: str | Path) -> Knowledge:
    path = Path(path)
    raw = _read_directory(path) if path.is_dir() else _read_object(path)
    if set(raw) - _KnowledgeData.__annotations__.keys():
        raise ValueError("Unsupported knowledge fields")
    data = cast(_KnowledgeData, raw)
    space, lexicon, bindings = _vocabulary(data)
    return Knowledge(
        space=space,
        bindings=bindings,
        lexicon=lexicon,
        unknown_response=data["unknown_response"],
        question_marks=data.get("question_marks", Knowledge.question_marks),
    )
