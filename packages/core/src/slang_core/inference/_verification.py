"""Read-only proposition checks in one selected memory."""

from dataclasses import dataclass, replace
from math import exp

from slang_core.inference._concept_lookup import verification_requests
from slang_core.models.common import UNION
from slang_core.models.possibility._interpretation import Interpretation


@dataclass(frozen=True)
class VerificationCandidate:
    reading: Interpretation
    log_weight: float

    @property
    def weight(self):
        return exp(self.log_weight)


def verify_steps(heap, reading, local):
    """Check every requested predicate without materializing all matching subjects."""
    operations = reading.operations + tuple(
        replace(e, kind=UNION) for e in reading.expectations
    )
    for target in dict.fromkeys(e.target for e in operations):
        conditions = tuple(e for e in operations if e.target == target)
        matched = False
        for _, filters in verification_requests(heap, conditions[0], conditions):
            yield
            if heap.matches_all(filters, local):
                matched = True
                break
        if not matched:
            return False
    return True
