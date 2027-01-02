"""Unknown descriptions acquire existing fields in independent possibilities."""

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.common import UNION
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Composition, Concept
from slang_language import Engine, load_knowledge


def test_registering_an_empty_description_does_not_publish_or_change_vocabulary():
    vocabulary = {"field": Concept("field")}
    heap = ConceptHeap(vocabulary)
    original = heap.space
    heap.introduce(("unseen",))
    assert heap.uses(vocabulary)
    assert "unseen" not in original.concepts
    assert "unseen" not in vocabulary
    assert not heap.space.concepts["unseen"].attributes
    assert not heap.stored_subjects()
    assert heap.meaning("unseen").coordinates == {"unseen": 1}
    extended = heap.space
    heap.introduce(("unseen",))
    assert heap.space is extended


@pytest.mark.parametrize("operation", ["input", UNION, ("multiply", "current", 0)])
def test_missing_field_is_inferred_only_in_the_branch_using_it(operation):
    concepts = {k: Concept(k) for k in ("subject", "field", "value")}
    state = new_memory(ConceptHeap(concepts))
    with state.heap.temporary():
        subject = state.heap.create(Composition({"subject"}))
        state.heap.commit({(subject, "field"): None}, roots=(subject,))
    # One branch interprets the operation; the other does not.
    result = execute(
        state,
        (
            Interpretation.of(BoundOperation(operation, subject, "field", "value")),
            Interpretation.of(),
        ),
    )
    assert result.published
    snapshots = [dict(local) for local, _ in state.parents()]
    assert len(snapshots) == 2
    assert sum(state.heap.has_attribute(subject, "field", p) for p in snapshots) == 1
    assert not concepts["subject"].attributes


@pytest.fixture
def knowledge():
    return load_knowledge("datasets/spatial-world")


def test_unknown_word_uses_grammar_and_publishes_inferred_attribute(knowledge):
    engine = Engine(knowledge)
    result = engine.infer("x move to kitchen", observation_id="one")
    assert result.execution.published
    operations = [
        op
        for r in result.execution.readings
        for op in r.operations
        if op.target == "unknown:x" and op.value == "kitchen"
    ]
    assert operations
    operation = operations[0]
    assert not engine.knowledge.concepts[operation.target].attributes
    assert any(
        engine.memory.heap.read(operation.target, "location", dict(p)) == "kitchen"
        for p, _ in engine.memory.parents()
    )
    assert not knowledge.lexicon.lookup("x")
    assert not Engine(knowledge).memory.heap.stored_subjects()
    assert engine.infer("x move to kitchen", observation_id="one").execution.duplicate

    before = tuple(engine.memory.parents())
    query = engine.infer("x where")
    assert tuple(engine.memory.parents()) == before
    assert any(c.value == "kitchen" for c in query.execution.candidates)
    assert any(c.value is None for c in query.execution.candidates)


def test_repeated_unknown_word_keeps_new_and_existing_subjects(knowledge):
    engine = Engine(knowledge)
    engine.infer("x move to kitchen")
    result = engine.infer("x move to garden")
    assert result.execution.published and result.execution.unresolved
    (sense,) = [s for s in engine.knowledge.lexicon.lookup("x") if s.shape.id == "noun"]
    original = sense.concept_id
    (other,) = engine.memory.heap.instances(original)
    snapshots = engine.memory.snapshots({(original, "location"), (other, "location")})
    assert {
        tuple(dict(p)[key] for key in ((original, "location"), (other, "location")))
        for p in snapshots
    } >= {("garden", None), ("kitchen", "garden")}


def test_unknown_operand_can_be_rendered_without_acquiring_the_targets_field(knowledge):
    engine = Engine(knowledge)
    result = engine.infer("cup move to somewhere")
    assert result.execution.published
    result = engine.interact("cup where")
    assert result.output == "somewhere"
    key = engine.knowledge.lexicon.lookup("somewhere")[0].concept_id
    assert not engine.memory.heap.has_attribute(key, "location")


def test_unknown_roles_come_from_the_supplied_grammar():
    from slang_core.models.relational import Shape, Slot
    from slang_core.models.semantic import SemanticSpace
    from slang_language import Knowledge
    from slang_language.language import LexicalSense, Lexicon

    atom = Shape("sample")
    frame = Shape("frame", declared_slots=(Slot("after", "sample"),), result=0)
    concepts = [Concept("frame"), Concept("fallback")]
    knowledge = Knowledge(
        SemanticSpace(concepts),
        Lexicon(
            {
                "frame": (LexicalSense("frame", 1),),
                "unknown": (LexicalSense("fallback", 1),),
            }
        ),
        "fallback",
        bindings={"frame": frame},
        shapes={"frame": frame, "sample": atom},
    )
    engine = Engine(knowledge)
    (formation,) = [
        f for f in engine.compose("frame unseen") if f.source.concept.id == "frame"
    ]
    assert formation.arguments[0].shape == atom
    assert not formation.arguments[0].source.concept.attributes


@pytest.mark.parametrize("cached", [False, True])
def test_learned_fields_remain_isolated_through_later_operations(cached):
    from slang_core.models.memory import Memory

    heap = ConceptHeap({k: Concept(k) for k in ("subject", "field", "red", "blue")})
    state = new_memory(heap) if cached else Memory(heap)
    with heap.temporary():
        subject = heap.create(Composition({"subject"}))
        heap.commit({}, roots=(subject,))
    execute(
        state,
        (
            Interpretation.of(BoundOperation("input", subject, "field", "red")),
            Interpretation.of(BoundOperation("input", subject, "field", "blue")),
        ),
    )
    execute(
        state,
        (
            Interpretation.of(
                BoundOperation(("multiply", "current", -1), subject, "field")
            ),
        ),
    )
    fields = [
        heap.field(subject, "field", dict(local)).coordinates
        for local, _ in state.parents()
    ]
    assert fields == [{"red": -1}, {"blue": -1}]
    assert not heap.space.concepts["subject"].attributes


def test_unknown_formation_and_optimized_execution_use_the_same_readings(knowledge):
    engine = Engine(knowledge)
    expected = engine.interpret("red unseen move to kitchen")
    actual = engine.infer("red unseen move to kitchen").execution.readings
    assert {(r.operations, r.viable) for r in actual} == {
        (r.operations, r.viable) for r in expected
    }


def test_later_example_can_extend_the_same_unknown_without_forcing_that_choice(
    knowledge,
):
    engine = Engine(knowledge)
    engine.infer("unseen move to kitchen")
    original = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    result = engine.infer("unseen is red")
    assert result.execution.published and result.execution.unresolved
    (fresh,) = engine.memory.heap.instances(original)
    worlds = [dict(local) for local, _ in engine.memory.parents()]
    assert any(
        engine.memory.heap.read(original, "location", local) == "kitchen"
        and engine.memory.heap.read(original, "color_value", local) == "red"
        for local in worlds
    )
    assert any(
        engine.memory.heap.read(original, "color_value", local) is None
        and engine.memory.heap.read(fresh, "color_value", local) == "red"
        for local in worlds
    )
    assert not engine.knowledge.concepts[original].attributes


def test_resuming_with_session_knowledge_preserves_unknown_spelling(knowledge):
    engine = Engine(knowledge)
    engine.infer("cup move to somewhere")
    resumed = Engine(engine.knowledge, engine.memory)
    assert resumed.interact("cup where").output == "somewhere"
