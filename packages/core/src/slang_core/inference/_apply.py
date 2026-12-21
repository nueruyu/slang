"""Evaluate one atomic update against one branch of memory."""

from slang_core.memory import (
    Attribute,
    Calculation,
    Confidence,
    Memory,
    Presence,
    Removals,
    SupportLevels,
    Values,
    members,
    pack,
)
from slang_core.relational import ACTIONS
from slang_core.semantic import combine_values

from ._operations import Effect


def apply_plan(state, plan, inherited, local, derived, confidence):
    initial = {
        edge.key: (
            state.heap.initial_values(*edge.key, local)
            if state.heap.is_temporary(edge.target)
            else inherited[edge.key]
        )
        for edge in plan.initial
    }
    setup = _evaluate(
        state,
        inherited | initial,
        plan.initial,
        derived,
        local,
        confidence,
        initialize=True,
    )
    if setup is None:
        return None
    current = local | setup
    for e in plan.effects:
        if ACTIONS[e.kind].replacement:
            for address in (e.target, e.value):
                if address is not None and not state.heap.has_attribute(
                    address, e.attribute, current
                ):
                    return None
    writes = _evaluate(
        state, inherited | setup, plan.effects, derived, current, confidence
    )
    if writes is None:
        return None
    patch = setup | writes
    for address in plan.operands:
        patch[address, Presence()] = address
    for edge in plan.initial:
        if state.heap.is_temporary(edge.target) or (
            edge.target in state.heap.conditional
            and local.get((edge.target, Presence())) is None
        ):
            patch[edge.target, Presence()] = edge.target
    for edge in plan.effects:
        for address in (edge.target, edge.value):
            if state.heap.is_temporary(address):
                patch[address, Presence()] = address
    for key, value in patch.items():
        if value == frozenset() and state.heap.read(*key, local | {key: None}) is None:
            patch[key] = None
    return patch


def _accept(patch, local, action, effect, current, previous, strength):
    """Record competing strengths even when a stronger value stays active."""
    if not action.edits_member and not action.replacement:
        return True
    member = effect.value if action.edits_member else None
    trust = effect.target, Confidence(effect.attribute, member)
    levels = patch.get(trust, local.get(trust))
    if levels is None:
        values = members(current)
        present = member in values if action.edits_member else bool(values)
        excluded = member in previous
        conflict = excluded if action.member == "include" else present
        if action.replacement:
            conflict = bool(values) and values != {effect.value}
        if strength == 1 and not conflict:
            return True
        levels = SupportLevels(1.0 if present else None, 1.0 if excluded else None)
    if action.replacement:
        patch[trust], accepted = levels.assign(current, effect.value, strength)
        return accepted
    positive = action.member == "include"
    patch[trust] = levels.observe(positive, strength)
    opposite = levels.negative if positive else levels.positive
    return opposite is None or strength >= opposite


def _evaluate(
    state: Memory,
    before: dict[Attribute, Values],
    effects: tuple[Effect, ...],
    derived: dict,
    local,
    confidence,
    *,
    initialize: bool = False,
) -> dict[Attribute, Values] | None:
    patch: dict[Attribute, Values] = {}
    heap = state.heap
    for effect in effects:
        strength = confidence[effect.target]
        key = effect.key
        history = effect.target, Removals(effect.attribute)
        previous = members(
            patch.get(history, before.get(history, heap.local(*history)))
        )
        action = ACTIONS[effect.kind]
        current = patch.get(key, before.get(key))
        if not _accept(patch, local, action, effect, current, previous, strength):
            continue
        if action.replacement:
            if previous:
                patch[history] = None
            patch[key] = effect.value if effect.value is not None else frozenset()
            continue
        if action.edits_member:
            if effect.value is None:
                return None
            values = members(current)
            updated, removed = action.edit(values, previous, effect.value)
            if removed != previous:
                patch[history] = pack(removed)
            if updated != values or initialize:
                # Empty is a computed local result. None would expose the
                # inherited value again when the last member is removed.
                patch[key] = pack(updated) if updated else frozenset()
            continue
        if current is None or isinstance(current, frozenset) or effect.value is None:
            return None
        operation = (effect.kind, current, effect.value)
        if operation not in derived:
            value = combine_values(
                heap.meaning(current), heap.meaning(effect.value), effect.kind
            )
            derived[operation] = heap.allocate(
                value, calculation=Calculation(effect.kind, effect.value)
            )
        patch[key] = derived[operation]
    return patch
