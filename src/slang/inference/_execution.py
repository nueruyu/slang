"""Evaluate candidate effects against a single pre-turn snapshot."""

from dataclasses import dataclass

from slang.memory import Address, Attribute, Evidence, Patch, State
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


def execute(
    state: State, readings: tuple[Interpretation, ...], *, question: bool = False
) -> Execution:
    viable = [r for r in readings if r.score > 0]
    supported = compatible_readings(
        [tuple(c.affinity for c in r.comparisons) for r in viable]
    )
    viable = [r for r, keep in zip(viable, supported, strict=True) if keep]
    if not viable:
        return Execution(readings, unresolved=True)
    if question or any(e.kind == "read" for r in readings for e in r.effects):
        return Execution(readings, query=True, answer=_query(state, viable))

    with state.heap.temporary():
        derived = {}
        options = [_evaluate(state, r.effects, derived) for r in viable]
        evidence = (
            Evidence(r.score, tuple(c.affinity for c in r.comparisons)) for r in viable
        )
        changes = state.publish(options, evidence=evidence)
        return Execution(
            readings, changes, unresolved=any(p != options[0] for p in options)
        )


def _query(state: State, readings: list[Interpretation]) -> Address | None:
    keys = set()
    for reading in readings:
        reads = {(e.target, e.attribute) for e in reading.effects if e.kind == "read"}
        if len(reads) != 1:
            return None
        conditions = [e for e in reading.effects if e.kind != "read"]
        if all(
            e.kind == "assign"
            and e.value is not None
            and state.resolve({(e.target, e.attribute)}) == e.value
            for e in conditions
        ):
            keys.update(reads)
    if len({axis for _, axis in keys}) != 1:
        return None
    return state.resolve(keys)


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
