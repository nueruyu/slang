import json
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

from ._knowledge import Knowledge
from .inference import InputExpectation
from .language import LexicalSense, Lexicon
from .memory import DialogueSymbols
from .semantics import (
    CompositionProjection,
    Concept,
    SemanticSpace,
    SemanticVector,
    TemporalElement,
    TemporalPattern,
    TemporalSequence,
)


class _ConceptData(TypedDict):
    description: NotRequired[str]
    specificity: NotRequired[float]
    vector: dict[str, float]


class _SenseData(TypedDict):
    concept: str
    prior: float


class _SymbolData(TypedDict):
    input: str
    output: str
    end: str


class _ElementData(TypedDict):
    vector: dict[str, float]
    importance: NotRequired[float]


class _PatternData(TypedDict):
    id: str
    depth: int
    before: NotRequired[dict[str, float]]
    after: NotRequired[dict[str, float]]
    elements: NotRequired[list[_ElementData]]
    min_distance: int
    max_distance: int
    weight: float
    shared_axes: NotRequired[list[str]]


class _ProjectionData(TypedDict):
    left: NotRequired[dict[str, dict[str, float]]]
    right: NotRequired[dict[str, dict[str, float]]]


class _VocabularyData(TypedDict):
    concepts: dict[str, _ConceptData]
    lexicon: dict[str, list[_SenseData]]


class _ExpectationData(TypedDict):
    cue: str
    side: Literal["before", "after"]
    axes: list[str]


class _KnowledgeData(_VocabularyData):
    symbols: _SymbolData
    unknown_response: str
    temporal_patterns: list[_PatternData]
    input_expectations: NotRequired[list[_ExpectationData]]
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


def _read_patterns(directory: Path) -> list[object]:
    result: list[object] = []
    for path in sorted(directory.rglob("*.json")):
        entries = _read_json(path)
        if not isinstance(entries, list):
            raise ValueError(f"Expected a JSON array in {path}")
        result.extend(entries)
    return result


def _read_directory(directory: Path) -> dict[str, object]:
    manifest = _read_object(directory / "knowledge.json")
    if set(manifest) - {"input_expectations"} != {"symbols", "unknown_response"}:
        raise ValueError("Directory manifest must define symbols and unknown_response")
    projection = directory / "composition_projection.json"
    legacy_axes = directory / "axes"
    if legacy_axes.exists():
        manifest["axes"] = _read_object_sections(legacy_axes)
    return {
        **manifest,
        "concepts": _read_object_sections(directory / "concepts"),
        "lexicon": _read_object_sections(directory / "lexicon"),
        "temporal_patterns": _read_patterns(directory / "temporal"),
        "composition_projection": _read_object(projection) if projection.exists() else {},
    }


def _combine_legacy_concepts(raw: dict[str, object]) -> dict[str, object]:
    """Normalize the former split schema at the input boundary only."""
    axes = cast(dict[str, object], raw.pop("axes"))
    vectors = cast(dict[str, object], raw["concepts"])
    duplicates = axes.keys() & vectors.keys()
    if duplicates:
        raise ValueError(f"Duplicate concept IDs in legacy knowledge: {sorted(duplicates)}")
    entries = {key: {"vector": vector} for key, vector in vectors.items()}
    return {**raw, "concepts": {**axes, **entries}}


def _concept(key: str, entry: _ConceptData) -> Concept:
    if not isinstance(entry, dict) or not isinstance(entry.get("vector"), dict):
        raise ValueError(f"Expected a vector for concept {key}")
    if entry.keys() - {"vector", "description", "specificity"}:
        raise ValueError(f"Unsupported fields for concept {key}")
    return Concept(
        key, SemanticVector(entry["vector"]),
        description=entry.get("description", ""), specificity=entry.get("specificity"),
    )


def _vocabulary(data: _VocabularyData) -> tuple[SemanticSpace, Lexicon]:
    space = SemanticSpace([_concept(key, entry) for key, entry in data["concepts"].items()])
    lexicon = Lexicon({
        word: tuple(LexicalSense(s["concept"], s["prior"]) for s in senses)
        for word, senses in data["lexicon"].items()
    })
    return space, lexicon


def load_vocabulary(path: str | Path) -> tuple[SemanticSpace, Lexicon]:
    """Load concept and word fragments without requiring a dialogue configuration."""
    directory = Path(path)
    space, lexicon = _vocabulary(cast(_VocabularyData, {
        "concepts": _read_object_sections(directory / "concepts"),
        "lexicon": _read_object_sections(directory / "lexicon"),
    }))
    if lexicon.concept_ids - space.concepts.keys():
        raise ValueError("Lexicon references unknown concepts")
    return space, lexicon


def load_knowledge(path: str | Path) -> Knowledge:
    path = Path(path)
    raw = _read_directory(path) if path.is_dir() else _read_object(path)
    if set(raw) - {
        "axes", "concepts", "lexicon", "symbols", "unknown_response",
        "temporal_patterns", "composition_projection", "input_expectations",
    }:
        raise ValueError("Unsupported knowledge fields")
    if "axes" in raw:
        raw = _combine_legacy_concepts(raw)
    data = cast(_KnowledgeData, raw)
    space, lexicon = _vocabulary(data)
    return Knowledge(
        space=space,
        lexicon=lexicon,
        symbols=DialogueSymbols(**data["symbols"]),
        unknown_response=data["unknown_response"],
        temporal_patterns=tuple(_pattern(item) for item in data["temporal_patterns"]),
        input_expectations=tuple(
            InputExpectation(item["cue"], item["side"], tuple(item["axes"]))
            for item in data.get("input_expectations", [])
        ),
        composition_projection=CompositionProjection(
            left={
                axis: SemanticVector(vector)
                for axis, vector in data.get("composition_projection", {}).get("left", {}).items()
            },
            right={
                axis: SemanticVector(vector)
                for axis, vector in data.get("composition_projection", {}).get("right", {}).items()
            },
        ),
    )


def _pattern(item: _PatternData) -> TemporalPattern | TemporalSequence:
    if "elements" in item:
        if {"before", "after", "shared_axes"} & item.keys():
            raise ValueError("Cannot mix sequence and pair fields")
        return TemporalSequence(
            item["id"], item["depth"],
            tuple(TemporalElement(SemanticVector(e["vector"]), e.get("importance", 1.0))
                  for e in item["elements"]),
            item["min_distance"], item["max_distance"], item["weight"],
        )
    return TemporalPattern(
        item["id"], item["depth"], SemanticVector(item["before"]),
        SemanticVector(item["after"]), item["min_distance"],
        item["max_distance"], item["weight"], tuple(item.get("shared_axes", ())),
    )
