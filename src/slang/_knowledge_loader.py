import json
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

from ._knowledge import Knowledge
from .inference import (
    CompositionRelation,
    CompositionRule,
    CompositionSlot,
    ScoringPolicy,
)
from .language import LexicalSense, Lexicon
from .memory import EvaluationRule
from .semantics import (
    Axis,
    BackgroundEntry,
    CompositionProjection,
    Concept,
    SemanticSpace,
    SemanticVector,
)


class _AxisData(TypedDict):
    description: str
    vector: dict[str, float]


class _SenseData(TypedDict):
    concept: str
    prior: float


class _SlotData(TypedDict):
    target: dict[str, float]
    role: NotRequired[str]
    canonical_concept: NotRequired[str]


class _RelationData(TypedDict):
    left_role: str
    right_role: str
    axes: list[str]
    weight: NotRequired[float]


class _CompositionData(TypedDict):
    id: str
    predicate: str
    slots: list[_SlotData]
    relations: NotRequired[list[_RelationData]]


class _EvaluationData(TypedDict):
    operation: Literal["assign", "query"]
    relation: str
    subject_role: str
    value_role: str


class _ProjectionData(TypedDict):
    left: NotRequired[dict[str, dict[str, float]]]
    right: NotRequired[dict[str, dict[str, float]]]


class _BackgroundData(TypedDict):
    id: str
    vector: dict[str, float]
    span_length: NotRequired[int]


class _KnowledgeData(TypedDict):
    axes: dict[str, _AxisData]
    concepts: dict[str, dict[str, float]]
    lexicon: dict[str, list[_SenseData]]
    compositions: list[_CompositionData]
    evaluations: dict[str, _EvaluationData]
    scoring: NotRequired[dict[str, float]]
    unknown_predicate: str
    composition_projection: NotRequired[_ProjectionData]
    background: NotRequired[list[_BackgroundData]]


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


def _read_list_sections(directory: Path, *, required: bool) -> list[object]:
    result: list[object] = []
    paths = sorted(directory.rglob("*.json"))
    if required and not paths:
        raise ValueError(f"No knowledge fragments in {directory}")
    for path in paths:
        entries = _read_json(path)
        if not isinstance(entries, list):
            raise ValueError(f"Expected a JSON array in {path}")
        result.extend(entries)
    return result


def _read_directory(directory: Path) -> dict[str, object]:
    manifest = _read_object(directory / "knowledge.json")
    if set(manifest) != {"unknown_predicate"}:
        raise ValueError("Directory knowledge.json must define only unknown_predicate")
    return {
        **manifest,
        "axes": _read_object_sections(directory / "axes"),
        "concepts": _read_object_sections(directory / "concepts"),
        "lexicon": _read_object_sections(directory / "lexicon"),
        "compositions": _read_list_sections(directory / "compositions", required=True),
        "evaluations": _read_object(directory / "evaluations.json"),
        "background": _read_list_sections(directory / "background", required=False),
        **{
            name: _read_object(directory / f"{name}.json")
            for name in ("scoring", "composition_projection")
            if (directory / f"{name}.json").exists()
        },
    }


def load_knowledge(path: str | Path) -> Knowledge:
    path = Path(path)
    raw = _read_directory(path) if path.is_dir() else _read_object(path)
    data = cast(_KnowledgeData, raw)
    return Knowledge(
        space=SemanticSpace([
            Axis(key, axis["description"], SemanticVector(axis["vector"]))
            for key, axis in data["axes"].items()
        ]),
        concepts={
            key: Concept(key, SemanticVector(vector))
            for key, vector in data["concepts"].items()
        },
        lexicon=Lexicon({
            word: tuple(LexicalSense(s["concept"], s["prior"]) for s in senses)
            for word, senses in data["lexicon"].items()
        }),
        compositions=tuple(
            CompositionRule(
                rule["id"],
                rule["predicate"],
                tuple(
                    CompositionSlot(
                        SemanticVector(slot["target"]),
                        slot.get("role"),
                        slot.get("canonical_concept"),
                    )
                    for slot in rule["slots"]
                ),
                tuple(
                    CompositionRelation(
                        relation["left_role"],
                        relation["right_role"],
                        tuple(relation["axes"]),
                        relation.get("weight", 1.0),
                    )
                    for relation in rule.get("relations", [])
                ),
            )
            for rule in data["compositions"]
        ),
        evaluations={
            predicate: EvaluationRule(predicate, **rule)
            for predicate, rule in data["evaluations"].items()
        },
        scoring=ScoringPolicy(**data.get("scoring", {})),
        unknown_predicate=data["unknown_predicate"],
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
        background=tuple(
            BackgroundEntry(entry["id"], SemanticVector(entry["vector"]), entry.get("span_length"))
            for entry in data.get("background", [])
        ),
    )
