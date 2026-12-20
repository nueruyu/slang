"""Read domain definitions independently of a surface vocabulary."""

from dataclasses import replace
from typing import NotRequired, TypedDict

from .relational import Operation, ResultKind, Shape
from .semantic import Concept, SemanticVector

__all__ = ["concept_from_data", "attach_effect"]


class _ConceptData(TypedDict):
    description: NotRequired[str]
    specificity: NotRequired[float]
    vector: NotRequired[dict[str, float]]
    labels: NotRequired[list[str]]
    attributes: NotRequired[dict[str, list[str]]]


def concept_from_data(key: str, entry: _ConceptData) -> Concept:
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


def attach_effect(shape: Shape, structure: dict, axes: set[str]) -> Shape:
    """Resolve local slot names once, before any candidates are generated."""
    if set(structure) != {"slots"} or any(
        set(s) - {"effect", "weights"} for s in structure["slots"].values()
    ):
        raise ValueError("Unexpected structure or slot fields")
    slots = structure["slots"]
    indexes = {s.name: i for i, s in enumerate(shape.slots)}
    if slots.keys() != indexes.keys():
        raise ValueError(f"Slot mismatch for {shape.id}")

    def weighted(slot):
        weights = slots[slot.name].get("weights", {})
        if not isinstance(weights, dict) or weights.keys() - axes:
            raise ValueError("Invalid comparison axes")
        return replace(slot, weights=tuple(weights.items()))

    shape = replace(shape, declared_slots=tuple(weighted(s) for s in shape.slots))
    owners = [
        (name, body["effect"]) for name, body in slots.items() if "effect" in body
    ]
    if len(owners) != 1:
        raise ValueError("Expected one effect owner")
    owner, raw = owners[0]
    fields = dict(raw)
    if fields.keys() - {
        "result_kind",
        "action",
        "attribute",
        "operand",
        "role",
        "compare_role",
        "compare_on",
        "transform",
        "transforms",
    }:
        raise ValueError("Unknown operation fields")
    kind = ResultKind(fields.pop("result_kind"))
    if "operand" in fields:
        ref = fields["operand"]
        if ref not in indexes:
            raise ValueError("Unknown operand slot")
        fields["operand"] = indexes[ref]
    if "transforms" in fields:
        fields["transforms"] = tuple(fields["transforms"].items())
    index = indexes[owner]
    if kind is ResultKind.ROLE:
        fields["operand"] = index
    elif fields.pop("transform", False):
        fields["predicate"] = index
    else:
        fields["target"] = index
    op = Operation(kind, **fields)
    op.validate(shape, axes)
    return shape.with_effect(op)
