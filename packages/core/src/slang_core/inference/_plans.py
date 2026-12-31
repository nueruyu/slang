"""Resolve possible bindings in one parent memory."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

from slang_core.memory import Memory, Support
from slang_core.semantic import SemanticVector

from ._bound_operation import BoundOperation
from ._evidence import _Input
from ._operands import OperandWeights, unweighted_interpretations
from ._operations import Interpretation
from ._references import SubjectChoices, bind_writes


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
    choices: SubjectChoices,
    local,
    prefix,
    sequence,
) -> Iterator[_Plan]:
    pending = []
    for r in unweighted_interpretations(viable):
        bindings = bind_writes(state, r.operations, choices, local)
        for operations, targets, initial, fresh, candidates in bindings:
            requirements = tuple(
                req.in_world(state.heap, local, targets) for req in r.requirements
            )
            pending.append(
                (
                    replace(r, requirements=requirements),
                    operations,
                    targets,
                    initial,
                    fresh,
                    candidates,
                )
            )
    weights = OperandWeights(
        (r for r, *_ in pending),
        state.heap.space_for(local),
        heap=state.heap,
        local=local,
    )
    for base, operations, targets, initial, fresh, candidates in pending:
        for r in weights.weigh(base):
            expectations = tuple(
                replace(e, target=targets[e.target])
                for e in r.expectations
                if e.target in targets
            )
            inputs = _Input(
                prefix,
                frozenset(local.items()),
                r.comparisons,
                tuple(targets.items()),
                candidates,
                expectations,
                state.reference_prior,
                r.log_prior,
            )
            inputs = replace(inputs, parents=inputs.parent_dependencies(state.heap))
            evidence = inputs.evaluate(state.heap, {}, confidence, sequence)
            support = Support(evidence.log_weight, frozenset({evidence}))
            yield _Plan(support, operations, initial, fresh)
