"""Default composition of the public inference API."""

from slang_core._composition import (
    FormationSource,
    Inference,
    execute,
    new_memory,
    observe,
)

__all__ = ["Inference", "FormationSource", "execute", "new_memory", "observe"]
