"""Resolve possible bindings in one parent memory."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

from slang_core.memory import Memory, Support
from slang_core.semantic import SemanticVector

from ._bound_operation import BoundOperation
from ._concept_lookup import ConceptLookup, select_concepts
from ._evidence import _Input
from ._operands import prepare_interpretations
from ._operations import Interpretation


@dataclass(frozen=True)
class _Plan:
    support: Support
    operations: tuple[BoundOperation, ...]
    initial: tuple[tuple[int | str, str, SemanticVector], ...]
    fresh: frozenset[int]


def plans(
    state: Memory,
    viable: list[Interpretation],
    confidence: float,
    choices: ConceptLookup,
    local,
    prefix,
    sequence,
) -> Iterator[_Plan]:
    for reading in prepare_interpretations(viable, state, local=local):
        if reading.relation_world is not None and reading.relation_world != frozenset(
            local.items()
        ):
            continue
        for binding in select_concepts(state, reading.operations, choices, local):
            yield _plan(state, reading, binding, prefix, local, confidence, sequence)


def _plan(state, reading, binding, prefix, local, confidence, sequence):
    operations, targets, initial, fresh, candidates = binding
    expectations = tuple(
        replace(e, target=targets[e.target])
        for e in reading.expectations
        if e.target in targets
    )
    inputs = _Input(
        prefix,
        frozenset(local.items()),
        reading.comparisons,
        tuple(targets.items()),
        candidates,
        expectations,
        state.selection_weights,
        reading.log_prior,
    )
    inputs = replace(inputs, parents=inputs.parent_dependencies(state.heap))
    evidence = inputs.evaluate(state.heap, {}, confidence, sequence)
    return _Plan(
        Support(evidence.log_weight, frozenset({evidence})),
        operations,
        initial,
        fresh,
    )
