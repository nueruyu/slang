from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EvaluationRule:
    predicate: str
    operation: Literal["assign", "query"]
    relation: str
    subject_role: str
    value_role: str

    def __post_init__(self) -> None:
        if self.operation not in ("assign", "query"):
            raise ValueError(f"Unknown memory operation: {self.operation}")
        if self.subject_role == self.value_role:
            raise ValueError("Subject and value roles must differ")
