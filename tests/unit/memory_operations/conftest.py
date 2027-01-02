import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Concept


@pytest.fixture
def state():
    concepts = [
        Concept("entity", scale=0.125),
        Concept(
            "cup", {"entity"}, attributes={"location": set(), "color_value": set()}
        ),
        Concept("color", scale=0.25),
        Concept("color_value"),
        Concept("location"),
        Concept("red", {"color"}),
        Concept("blue", {"color"}),
        *(
            Concept(place, attributes={"location": set()})
            for place in ("kitchen", "garden", "school", "office")
        ),
    ]
    return new_memory(ConceptHeap({c.id: c for c in concepts}))


@pytest.fixture
def apply(state):
    def operation(kind, target, attribute, value=None):
        return execute(
            state, (Interpretation.of(BoundOperation(kind, target, attribute, value)),)
        )

    return operation
