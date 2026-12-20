"""Evaluate one atomic update against one branch of memory."""

from slang_core.memory import (
    Attribute,
    Calculation,
    Memory,
    Presence,
    Removals,
    Values,
    members,
    pack,
)
from slang_core.relational import ACTIONS
from slang_core.semantic import combine_values

from ._operations import Effect


def apply_plan(state, plan, inherited, local, derived):
    initial = {
        edge.key: (
            state.heap.initial_values(*edge.key, local)
            if state.heap.is_temporary(edge.target)
            else inherited[edge.key]
        )
        for edge in plan.initial
    }
    setup = _evaluate(
        state, inherited | initial, plan.initial, derived, initialize=True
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
    writes = _evaluate(state, inherited | setup, plan.effects, derived)
    if writes is None:
        return None
    patch = setup | writes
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


def _evaluate(
    state: Memory,
    before: dict[Attribute, Values],
    effects: tuple[Effect, ...],
    derived: dict,
    *,
    initialize: bool = False,
) -> dict[Attribute, Values] | None:
    patch: dict[Attribute, Values] = {}
    heap = state.heap
    for effect in effects:
        key = effect.key
        history = effect.target, Removals(effect.attribute)
        previous = members(
            patch.get(history, before.get(history, heap.local(*history)))
        )
        action = ACTIONS[effect.kind]
        if action.replacement:
            if previous:
                patch[history] = None
            patch[key] = effect.value if effect.value is not None else frozenset()
            continue
        current = before[key]
        if action.edits_member:
            if effect.value is None:
                return None
            values = members(patch.get(key, current))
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
