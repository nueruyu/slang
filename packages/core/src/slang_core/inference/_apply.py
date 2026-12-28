"""Evaluate each field expression in one parent memory."""

from itertools import product

from slang_core.common import substitute, variables
from slang_core.memory import Calculation, NegativeValues, Presence, members, pack
from slang_core.semantic import SemanticVector, evaluate, evaluate_field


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
            positives = pack(
                v for (a, v), sign in signs.items() if a == axis and sign > 0
            )
            negatives = pack(
                v for (a, v), sign in signs.items() if a == axis and sign < 0
            )
            if positives is None and heap.read(subject, axis) is not None:
                positives = frozenset()
            seed[subject, axis] = positives
            if negatives is not None:
                seed[subject, NegativeValues(axis)] = negatives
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
    current = heap.read(*key, local)
    negative = effect.target, NegativeValues(effect.attribute)
    previous = heap.read(*negative, local)
    if effect.calculated:
        operands = {"left": current, "right": effect.value}
        values = {}
        for name in variables(effect.kind):
            ref = operands[name]
            if ref is None or isinstance(ref, frozenset):
                return
            values[name] = heap.meaning(ref)
        for result in evaluate(effect.kind, **values):
            row = {
                key: heap.allocate(
                    result, calculation=Calculation(effect.kind, effect.value)
                )
            }
            if previous:
                row[negative] = None
            yield row
        return
    if effect.kind == "input" and any(
        ref is not None and not heap.has_attribute(ref, effect.attribute, local)
        for ref in (effect.target, effect.value)
    ):
        return
    coords = dict.fromkeys(members(current), 1) | dict.fromkeys(members(previous), -1)
    bindings = {"current": SemanticVector(coords)}
    expr = "current"
    for i, edge in enumerate(group):
        name = f"value{i}"
        bindings[name] = SemanticVector(
            {edge.value: 1} if edge.value is not None else {}
        )
        expr = substitute(edge.kind, current=expr, input=name)
    for result in evaluate_field(expr, **bindings):
        row = {}
        pos = pack(k for k, v in result.coordinates.items() if v > 0)
        neg = pack(k for k, v in result.coordinates.items() if v < 0)
        if neg != previous:
            row[negative] = neg
        if pos != current or effect.kind == "input":
            if pos is None and heap.read(*key, local | {key: None}) is not None:
                pos = frozenset()
            row[key] = pos
        yield row
