"""Resolve possible bindings in one parent memory."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace

from slang_core.memory import Evidence, Memory, Support
from slang_core.scoring import log_score
from slang_core.semantic import SemanticVector

from ._bound_operation import BoundOperation
from ._comparison import world_comparisons
from ._operations import Interpretation
from ._references import SubjectChoices, bind_writes


@dataclass(frozen=True)
class _Plan:
    support: Support
    operations: tuple[BoundOperation, ...]
    initial: tuple[tuple[int | str, str, SemanticVector], ...]
    expectations: tuple[BoundOperation, ...]
    fresh: frozenset[int]


def plans(
    state: Memory,
    viable: list[Interpretation],
    confidence: float,
    choices: SubjectChoices,
    local,
) -> Iterator[_Plan]:
    for r in viable:
        bindings = bind_writes(state, r.operations, choices, local)
        comparisons = world_comparisons(state.heap, r.comparisons, local)
        affinities = tuple(c.affinity for c in dict.fromkeys(comparisons))
        for operations, targets, initial, fresh, log_mass in bindings:
            base = r.log_prior + log_mass
            weight = log_score(base, comparisons, confidence)
            gains = defaultdict(list)
            for comparison in comparisons:
                if comparison.left in targets:
                    gains[targets[comparison.left]].append(comparison)
            evidence = Evidence(
                affinities,
                confidence,
                frozenset(
                    (t, log_score(0.0, tuple(gains[t]), confidence))
                    for t in targets.values()
                ),
            )
            expectations = tuple(
                replace(e, target=targets[e.target])
                for e in r.expectations
                if e.target in targets
            )
            support = Support(weight, frozenset({replace(evidence, log_prior=base)}))
            yield _Plan(support, operations, initial, expectations, fresh)
