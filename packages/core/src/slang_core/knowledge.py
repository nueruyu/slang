"""Read domain definitions independently of a surface vocabulary."""

from dataclasses import replace
from typing import NotRequired, TypedDict

from .common import formula, variables
from .relational import Operation, ResultKind, Shape
from .semantic import Concept, SemanticVector, evaluate_field

__all__ = ["concept_from_data", "attach_effect"]


class _ConceptData(TypedDict):
    description: NotRequired[str]
    labels: list[str] | dict[str, float]
    scale: NotRequired[float]
    partition: NotRequired[list[str]]
    attributes: NotRequired[dict[str, list[str]]]


def concept_from_data(key: str, entry: _ConceptData) -> Concept:
    if not isinstance(entry, dict) or "labels" not in entry:
        raise ValueError(f"Expected labels for {key}")
    if entry.keys() - {
        "labels",
        "attributes",
        "description",
        "partition",
        "scale",
    }:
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
    labels = entry["labels"]
    if isinstance(labels, dict):
        links = {}
        for parent, link in labels.items():
            if not isinstance(parent, str) or not parent:
                raise ValueError(f"Invalid parent for {key}")
            if type(link) in (int, float):
                links[parent] = link
            else:
                raise ValueError(f"Invalid parent link for {key}")
        parents = SemanticVector(links)
    else:
        parents = references(labels)
    partition = entry.get("partition", [])
    members = references(partition)
    if len(members) != len(partition) or ("partition" in entry and not members):
        raise ValueError(f"Invalid partition for {key}")
    if "scale" in entry and entry["scale"] is None:
        raise ValueError(f"Invalid scale for {key}")
    return Concept(
        key,
        parents,
        scale=entry.get("scale"),
        partition=members,
        attributes={axis: references(values) for axis, values in attributes.items()},
        description=entry.get("description", ""),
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

    def compile_slot(index, slot):
        rule = slots[slot.name]
        weights = rule.get("weights", {})
        if not isinstance(weights, dict) or weights.keys() - axes:
            raise ValueError("Invalid comparison axes")
        op = slot.effect
        if "effect" in rule:
            op = _operation(index, rule["effect"], indexes)
            op.validate(shape, axes)
            _validate_field(op)
        return replace(slot, effect=op, weights=tuple(weights.items()))

    return replace(
        shape,
        declared_slots=tuple(
            compile_slot(i, slot) for i, slot in enumerate(shape.slots)
        ),
    )


def _validate_field(op):
    """Check all possible unit signs before a data-defined operation runs."""
    if op.transform is not None:
        for sign in (-1, 1):
            unit = SemanticVector({0: sign})
            (result,) = evaluate_field(op.transform, input=unit)
            if not result.coordinates:
                raise ValueError("Expected a signed predicate operand")
    if op.action is None or not variables(op.action) & {"current", "input"}:
        return
    for current in (-1, 0, 1):
        for operand in (0, 1):
            tuple(
                evaluate_field(
                    op.action,
                    current=SemanticVector({0: current}),
                    input=SemanticVector({0: operand}),
                )
            )


def _operation(index, raw, indexes):
    fields = dict(raw)
    if fields.keys() - {
        "result_kind",
        "action",
        "attribute",
        "operand",
        "target",
        "role",
        "compare_role",
        "compare_on",
        "transform",
        "predicate",
    }:
        raise ValueError("Unknown operation fields")
    kind = ResultKind(fields.pop("result_kind"))
    if "operand" in fields:
        ref = fields["operand"]
        if ref not in indexes:
            raise ValueError("Unknown operand slot")
        fields["operand"] = indexes[ref]
    if "action" in fields and kind is not ResultKind.QUERY:
        fields["action"] = formula(fields["action"])
    predicate = fields.pop("predicate", False)
    if type(predicate) is not bool or (predicate and "transform" in fields):
        raise ValueError("Expected a predicate or an operand transform")
    if (predicate or "transform" in fields) and (
        "target" in fields or kind is ResultKind.ROLE
    ):
        raise ValueError("A predicate provides its own target")
    if "target" in fields:
        ref = fields["target"]
        if (
            ref not in indexes
            or "operand" in fields
            or kind is not ResultKind.STATEMENT
        ):
            raise ValueError("Expected a local target for an operand slot")
        fields["target"] = indexes[ref]
        fields["operand"] = index
    elif kind is ResultKind.ROLE:
        fields["operand"] = index
    elif "transform" in fields or predicate:
        if "transform" in fields:
            fields["transform"] = formula(fields["transform"])
        fields["predicate"] = index
    else:
        fields["target"] = index
    return Operation(kind, **fields)
