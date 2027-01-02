"""Validate simultaneous slot writes before and after reference binding."""

from slang_core.models.relational._bound_operation import BoundOperation


def _compatible_writes(
    operations: tuple[BoundOperation, ...], conflicts: set[str]
) -> tuple[BoundOperation, ...]:
    writes = {}
    for operation in operations:
        if operation.kind == "read":
            continue
        prior = writes.setdefault(operation.key, operation)
        if prior != operation and not (prior.is_union and operation.is_union):
            conflicts.add(operation.attribute)
    return operations
