"""An explicit empty input clears a value; an absent operation preserves it."""

import pytest
from slang_core import execute
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.memory import Memory
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Composition, Concept


@pytest.mark.parametrize("clear", [False, True])
def test_only_an_explicit_empty_update_clears_the_selected_subject(clear):
    heap = ConceptHeap({k: Concept(k) for k in ("object", "location", "garden")})
    with heap.temporary():
        subject = heap.create(Composition({"object"}))
        heap.commit({(subject, "location"): "garden"})
    state = Memory(heap)
    operations = (BoundOperation("input", subject, "location", None),) if clear else ()
    execute(state, (Interpretation.of(*operations),))
    assert heap.read(subject, "location") == (None if clear else "garden")
