"""Evaluate each field expression in one parent memory."""

from itertools import product

from slang_core.common import substitute, variables
from slang_core.memory import Calculation, Presence, pack
from slang_core.semantic import SemanticVector, evaluate


def apply_plan(state, plan, local):
    heap = state.heap
    present = plan.fresh | {
        e.target
        for e in plan.initial
        if heap.is_temporary(e.target)
        or (e.target in heap.conditional and local.get((e.target, Presence())) is None)
    }
    # A fresh construction already selected each sign at formation time.
    # Only existing subjects need to combine it with earlier observations.
    seed = _construction_fields(heap, present, plan.initial)
    updates = [e for e in plan.initial if e.target not in present]
    joined = {e.key for e in plan.effects if e.is_union}
    initial = [e for e in updates if e.key not in joined]
    effects = [e for e in updates if e.key in joined] + list(plan.effects)
    for setup in _evaluate(heap, local | seed, initial):
        current = local | seed | setup
        for writes in _evaluate(heap, current, effects):
            yield seed | setup | writes


def _construction_fields(heap, present, initial):
    seed = {(s, Presence()): s for s in present}
    for subject in present:
        fields = {e.attribute for e in initial if e.target == subject}
        if not fields:
            continue
        origin = heap.origin(subject)
        concept = origin.materialize(subject)
        signs = concept.signed_properties(heap.space.concepts)
        for axis in fields:
            field = SemanticVector(
                {v: weight for (a, v), weight in signs.items() if a == axis}
            )
            value = pack(field)
            if value is None and heap.read(subject, axis) is not None:
                value = frozenset()
            seed[subject, axis] = value
    return seed


def _evaluate(heap, local, effects):
    groups = {}
    for effect in effects:
        groups.setdefault(effect.key, []).append(effect)
    for rows in product(*(_field(heap, local, group) for group in groups.values())):
        yield {k: v for row in rows for k, v in row.items()}


def _field(heap, local, group):
    effect = group[0]
    key = effect.key
    current = heap.field(*key, local)
    if effect.calculated:
        operands = {
            "left": current,
            "right": SemanticVector(
                {effect.value: 1} if effect.value is not None else {}
            ),
        }
        values = {}
        for name in variables(effect.kind):
            refs = operands[name]
            if (
                not refs.coordinates
                and name == "left"
                and not heap.has_attribute(*key, local)
            ):
                return
            coordinates = {}
            for ref, weight in refs.coordinates.items():
                for coordinate, value in heap.meaning(ref).coordinates.items():
                    coordinates[coordinate] = (
                        coordinates.get(coordinate, 0) + weight * value
                    )
            values[name] = SemanticVector(coordinates)
        for result in evaluate(effect.kind, **values):
            row = {
                key: heap.allocate(
                    result, calculation=Calculation(effect.kind, effect.value)
                )
            }
            yield row
        return
    if effect.kind == "input" and any(
        ref is not None and not heap.has_attribute(ref, effect.attribute, local)
        for ref in (effect.target, effect.value)
    ):
        return
    bindings = {"current": current}
    expr = "current"
    for i, edge in enumerate(group):
        name = f"value{i}"
        bindings[name] = SemanticVector(
            {edge.value: 1} if edge.value is not None else {}
        )
        expr = substitute(edge.kind, current=expr, input=name)
    for result in evaluate(expr, **bindings):
        row = {}
        if result != current or effect.kind == "input":
            value = pack(result)
            if value is None and heap.read(*key, local | {key: None}) is not None:
                value = frozenset()
            row[key] = value
        yield row
