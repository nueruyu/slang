from slang_core.models.relational._operation import Operation, ResultKind
from slang_core.models.relational._shape import Shape, Slot

__all__ = ["Shape", "Slot", "Operation", "ResultKind"]

from ._bound_operation import BoundOperation
from ._formation import Formation, Occurrence
from ._operands import OperandRequirement

__all__ += ["Formation", "Occurrence", "BoundOperation", "OperandRequirement"]
