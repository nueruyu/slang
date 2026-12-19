import json
from graphlib import TopologicalSorter
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from slang.semantic import (
    Binding,
    CompositionProjection,
    Concept,
    Operation,
    SemanticSpace,
    SemanticVector,
    Shape,
    Slot,
)

from .language import LexicalSense, Lexicon
from .memory import DialogueSymbols, Knowledge
from .temporal import slot_paths


class _ConceptData(TypedDict):
    description: NotRequired[str]
    specificity: NotRequired[float]
    shape: NotRequired[str]
    vector: dict[str, float]


class _ShapeData(TypedDict):
    slots: NotRequired[list[dict]]
    result: NotRequired[str | int]
    parent: NotRequired[str]


class _SenseData(TypedDict):
    concept: str
    prior: float


class _SymbolData(TypedDict):
    input: str
    output: str
    end: str


class _ProjectionData(TypedDict):
    left: NotRequired[dict[str, dict[str, float]]]
    right: NotRequired[dict[str, dict[str, float]]]


class _VocabularyData(TypedDict):
    operations: NotRequired[dict]
    bindings: NotRequired[dict]
    alignment: NotRequired[dict]
    shapes: NotRequired[dict[str, _ShapeData]]
    concepts: dict[str, _ConceptData]
    lexicon: dict[str, list[_SenseData]]


class _KnowledgeData(_VocabularyData):
    symbols: _SymbolData
    unknown_response: str
    composition_projection: NotRequired[_ProjectionData]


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
    shapes = directory / "shapes.json"
    return {
        **{
            name: _read_object(directory / f"{name}.json")
            for name in ("bindings", "operations", "alignment")
            if (directory / f"{name}.json").exists()
        },
        "shapes": _read_object(shapes) if shapes.exists() else {},
        "concepts": _read_object_sections(directory / "concepts"),
        "lexicon": _read_object_sections(directory / "lexicon"),
    }


def _read_directory(directory: Path) -> dict[str, object]:
    if (directory / "temporal").exists():
        raise ValueError("Move temporal definitions into shape slots")
    manifest = _read_object(directory / "knowledge.json")
    if set(manifest) != {"symbols", "unknown_response"}:
        raise ValueError("Directory manifest must define symbols and unknown_response")
    projection = directory / "composition_projection.json"
    legacy_axes = directory / "axes"
    if legacy_axes.exists():
        manifest["axes"] = _read_object_sections(legacy_axes)
    return {
        **manifest,
        **_read_vocabulary(directory),
        "composition_projection": _read_object(projection)
        if projection.exists()
        else {},
    }


def _combine_legacy_concepts(raw: dict[str, object]) -> dict[str, object]:
    """Normalize the former split schema at the input boundary only."""
    axes = cast(dict[str, object], raw.pop("axes"))
    vectors = cast(dict[str, object], raw["concepts"])
    duplicates = axes.keys() & vectors.keys()
    if duplicates:
        raise ValueError(
            f"Duplicate concept IDs in legacy knowledge: {sorted(duplicates)}"
        )
    entries = {key: {"vector": vector} for key, vector in vectors.items()}
    return {**raw, "concepts": {**axes, **entries}}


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
    if not isinstance(entry, dict) or not isinstance(entry.get("vector"), dict):
        raise ValueError(f"Expected a vector for concept {key}")
    if entry.keys() - {"vector", "description", "specificity", "shape"}:
        raise ValueError(f"Unsupported fields for concept {key}")
    return Concept(
        key,
        SemanticVector(entry["vector"]),
        description=entry.get("description", ""),
        specificity=entry.get("specificity"),
    )


def _bindings(data: _VocabularyData, shapes: dict[str, Shape]) -> dict[str, Binding]:
    operations = {}
    for name, entry in data.get("operations", {}).items():
        fields = dict(entry)
        requirements = fields.pop("requires", {})
        operations[name] = Operation(
            **fields, requires=tuple((int(i), axis) for i, axis in requirements.items())
        )
    result = {}
    entries = dict(data.get("bindings", {}))
    for key, concept in data["concepts"].items():
        if "shape" in concept:
            if key in entries:
                raise ValueError("Duplicate binding")
            entries[key] = {"shape": concept["shape"]}
    axes = set(data["concepts"])
    for key, entry in entries.items():
        name = entry.get("shape")
        if key not in axes or entry.keys() - {"shape", "operation"}:
            raise ValueError(f"Invalid binding {key}")
        if not isinstance(name, str) or name not in shapes:
            raise ValueError(f"Expected a single known shape for concept {key}")
        operation = None
        if "operation" in entry:
            if entry["operation"] not in operations:
                raise ValueError("Unknown operation")
            operation = operations[entry["operation"]]
            operation.validate(shapes[name], axes)
        result[key] = Binding(shapes[name], operation)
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
    if set(raw) - {
        "axes",
        "bindings",
        "operations",
        "alignment",
        "shapes",
        "concepts",
        "lexicon",
        "symbols",
        "unknown_response",
        "composition_projection",
    }:
        raise ValueError("Unsupported knowledge fields")
    if "axes" in raw:
        raw = _combine_legacy_concepts(raw)
    data = cast(_KnowledgeData, raw)
    space, lexicon, bindings = _vocabulary(data)
    return Knowledge(
        space=space,
        bindings=bindings,
        alignment_paths=slot_paths(data.get("alignment", {})),
        lexicon=lexicon,
        symbols=DialogueSymbols(**data["symbols"]),
        unknown_response=data["unknown_response"],
        composition_projection=CompositionProjection(
            left={
                axis: SemanticVector(vector)
                for axis, vector in data.get("composition_projection", {})
                .get("left", {})
                .items()
            },
            right={
                axis: SemanticVector(vector)
                for axis, vector in data.get("composition_projection", {})
                .get("right", {})
                .items()
            },
        ),
    )
