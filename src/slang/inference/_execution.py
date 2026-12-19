"""Evaluate candidate effects against a single pre-turn snapshot."""

from dataclasses import dataclass

from slang.memory import Address, Attribute, Patch, State
from slang.scoring import compatible_readings
from slang.semantic import SemanticVector, combine_values

from ._operations import Effect, Interpretation


@dataclass(frozen=True)
class Execution:
    readings: tuple[Interpretation, ...]
    committed: Patch = frozenset()
    answer: Address | None = None
    query: bool = False
    unresolved: bool = False


def execute(state: State, readings: tuple[Interpretation, ...]) -> Execution:
    viable = [r for r in readings if r.score > 0]
    supported = compatible_readings(
        [tuple(c.affinity for c in r.comparisons) for r in viable]
    )
    viable = [r for r, keep in zip(viable, supported, strict=True) if keep]
    if not viable:
        return Execution(readings, unresolved=True)
    questions = [
        {(e.target, e.attribute) for e in r.effects if e.kind == "read"} for r in viable
    ]
    if any(questions):
        if not all(questions):
            return Execution(readings, unresolved=True)
        return Execution(
            readings, query=True, answer=state.resolve(set.union(*questions))
        )

    with state.heap.temporary():
        derived = {}
        options = [_evaluate(state, r.effects, derived) for r in viable]
        common = state.publish(options)
        return Execution(
            readings, common, unresolved=any(p != dict(common) for p in options)
        )


def _evaluate(
    state: State, effects: tuple[Effect, ...], derived: dict
) -> dict[Attribute, Address | None]:
    patch: dict[Attribute, Address | None] = {}
    heap = state.heap
    for effect in effects:
        key = (effect.target, effect.attribute)
        if effect.kind == "assign":
            patch[key] = effect.value
            continue
        current = patch[key] if key in patch else state.resolve({key})
        if effect.kind == "negate":
            assert effect.exclusion and effect.value
            if (
                current is None
                or current == effect.value
                or heap.read(current, effect.exclusion) is not None
            ):
                if effect not in derived:
                    derived[effect] = heap.derive(
                        SemanticVector({}), {effect.exclusion: effect.value}
                    )
                patch[key] = derived[effect]
            continue
        if current is None or effect.value is None:
            continue
        operation = (effect.kind, current, effect.value)
        if operation not in derived:
            value = combine_values(
                heap.meaning(current), heap.meaning(effect.value), effect.kind
            )
            derived[operation] = heap.allocate(value)
        patch[key] = derived[operation]
    return patch
