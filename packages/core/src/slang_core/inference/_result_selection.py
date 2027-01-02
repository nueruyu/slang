"""Select returned values from already evaluated, independent interpretations."""

from math import isclose

from slang_core.inference._answers import _normalize
from slang_core.inference._execution import Execution
from slang_core.models.relational import ResultKind


def select_result(
    readings,
    answers,
    verifications,
    *,
    published=False,
    changes=frozenset(),
    unresolved=False,
    duplicate=False,
):
    viable = [row for row in readings if row.viable]
    queries = [r for r in viable if r.result_kind is ResultKind.QUERY]
    checks = [r for r in viable if r.result_kind is ResultKind.VERIFY]
    statements = [r for r in viable if r.result_kind is ResultKind.STATEMENT]
    if queries or checks:
        candidates = _normalize(tuple(answers))
        multiple = any(
            len({e for e in r.operations if e.kind == "read"}) > 1 for r in queries
        )
        answer = None
        if candidates and not multiple and len({c.attribute for c in candidates}) == 1:
            first = candidates[0]
            if all(
                c.value == first.value or not isclose(first.weight, c.weight)
                for c in candidates[1:]
            ):
                answer = first.value
        verification = tuple(row.weight for row in verifications)
        return Execution(
            readings,
            query=True,
            published=published,
            committed=changes,
            candidates=candidates,
            answer=answer,
            proposed=tuple(r.operations for r in checks + statements),
            verification=tuple(verification),
        )
    if published:
        return Execution(readings, changes, unresolved=unresolved, published=True)
    if duplicate and statements:
        return Execution(readings, duplicate=True)
    return Execution(
        readings,
        unresolved=not viable
        or bool(statements)
        or len({r.expression for r in viable}) > 1,
    )
