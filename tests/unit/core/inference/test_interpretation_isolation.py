"""Independent interpretations cannot retract one another's results."""

from dataclasses import replace

from slang_core import Inference
from slang_core.implementations.storage import ConceptHeap
from slang_core.inference import ReadingSource
from slang_core.models.memory import Memory
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Concept


def memory():
    return Memory(
        ConceptHeap(
            {name: Concept(name) for name in ("cup", "location", "garden", "kitchen")}
        )
    )


def read():
    return Interpretation.of(BoundOperation("read", "cup", "location"))


def test_verification_cannot_veto_a_value_answer():
    state = memory()
    state.publish([{("cup", "location"): "garden"}])
    check = replace(
        Interpretation.of(BoundOperation("input", "cup", "location", "kitchen")),
        verifying=True,
    )
    task = Inference(state, (ReadingSource(state, (read(), check)),))
    result = task.finish()
    assert result.answer == "garden"
    assert state.heap.read("cup", "location") == "garden"


def test_question_and_statement_keep_independent_continuations():
    state = memory()
    state.publish([{("cup", "location"): "garden"}])
    write = Interpretation.of(BoundOperation("input", "cup", "location", "kitchen"))
    task = Inference(
        state, (ReadingSource(state, (write, read())), ReadingSource(state, (read(),)))
    )
    result = task.finish()
    assert {a.value for a in result.candidates} >= {"garden", "kitchen"}
    assert {
        state.heap.read("cup", "location", local) for local, _ in state.worlds()
    } >= {"garden", "kitchen"}
