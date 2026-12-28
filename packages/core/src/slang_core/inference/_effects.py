"""Validate simultaneous slot writes before and after reference binding."""

from slang_core.semantic import Effect


def _compatible_effects(
    effects: tuple[Effect, ...], conflicts: set[str]
) -> tuple[Effect, ...]:
    writes = {}
    for effect in effects:
        if effect.kind == "read":
            continue
        prior = writes.setdefault(effect.key, effect)
        if prior != effect and not (prior.is_union and effect.is_union):
            conflicts.add(effect.attribute)
    return effects
