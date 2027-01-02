import pytest
from slang_core.inference import BoundOperation, Interpretation, execute
from slang_core.memory import ConceptHeap, new_memory
from slang_core.semantic import Concept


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
