"""Normalize simultaneous edits before and after reference binding."""

from dataclasses import replace

from slang_core.relational import ACTIONS
from slang_core.semantic import Effect


def _compatible_effects(
    effects: tuple[Effect, ...], conflicts: set[str]
) -> tuple[Effect, ...]:
    """Simultaneous writes must agree regardless of traversal order."""
    # A reset removes previous knowledge. A simultaneous replacement
    # supplies the new value independently of slot traversal order.
    filled = {e.key for e in effects if e.kind == "assign"}
    effects = tuple(
        replace(e, kind="assign") if e.kind == "clear" else e
        for e in effects
        if e.kind != "clear" or e.key not in filled
    )
    writes = {}
    for effect in effects:
        if effect.kind == "read":
            continue
        # A whole-axis write overlaps every member. Set operations
        # modify only one member, independently of the others.
        targets = writes.setdefault(effect.key, {})
        member = effect.value if ACTIONS[effect.kind].edits_member else None
        if targets and (member is None or None in targets) and member not in targets:
            conflicts.add(effect.attribute)
        if targets.setdefault(member, effect) != effect:
            conflicts.add(effect.attribute)
    return effects
