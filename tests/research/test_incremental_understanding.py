"""Contract cases for retained overlapping concepts, not preferred real-world readings."""

from dataclasses import replace

import pytest
from slang_core.models.semantic import Concept, SemanticSpace
from slang_language import Engine, load_knowledge
from slang_language.language import LexicalSense, Lexicon


@pytest.fixture
def knowledge():
    original = load_knowledge("datasets/spatial-world")
    concepts = list(original.concepts.values())
    concepts.append(Concept("silver_test", attributes={"color_value": {"white"}}))
    lexicon = dict(original.lexicon.entries)
    shape = original.lexicon.lookup("red")[0].shape
    # Select an explicitly supplied modifier, never infer its meaning from spelling.
    red = next(
        s
        for s in original.lexicon.lookup("red")
        if (s.shape or original.bindings[s.concept_id]).operations
    )
    shape = red.shape or original.bindings[red.concept_id]
    lexicon["silver"] = (LexicalSense("silver_test", 1, shape),)
    return replace(original, space=SemanticSpace(concepts), lexicon=Lexicon(lexicon))


def signatures(readings):
    return sorted(
        (repr(r.operations), repr(r.expression), r.log_prior) for r in readings
    )


def test_batch_and_chunked_input_have_identical_meanings(knowledge):
    batch = Engine(knowledge).interpret("red cup is light")
    stream = Engine(knowledge).begin()
    stream.feed("red cup")
    before = dict(stream.meanings)
    assert before
    stream.feed("is light")
    assert all(
        all(
            actual is expected
            for actual, expected in zip(stream.meanings[k], v, strict=True)
        )
        for k, v in before.items()
    )
    assert signatures(stream.interpretations) == signatures(batch)


def test_completed_prefix_does_not_discard_unfinished_meanings(knowledge):
    stream = Engine(knowledge).begin()
    stream.feed("red cup is light")
    completed = [r for r in stream.interpretations if r.operations]
    assert completed
    previous = stream.chart.spans[0, 4]
    stream.add("cup")
    assert stream.chart.spans[0, 4] is previous
    assert any(f.complete for f in stream.formations)
    assert any(not f.complete for cells in stream.chart.spans.values() for f in cells)


def test_red_blue_can_be_a_whole_new_concept(knowledge):
    stream = Engine(knowledge).begin()
    stream.feed("red blue is silver")
    assert any(
        any(
            r.meaning == "unknown:red blue"
            or getattr(r.meaning, "labels", ()) == {"unknown:red blue"}
            for r in reading.requirements
        )
        for reading in stream.interpretations
    )
    assert any("unknown:red blue" in repr(r.operations) for r in stream.interpretations)


def test_observing_a_prefix_does_not_publish_an_arbitrary_reading(knowledge):
    engine = Engine(knowledge)
    stream = engine.begin()
    stream.feed("red cup is light")
    assert not engine.memory.heap.facts()
    assert not engine.memory.branches
    first = stream.finish()
    before = tuple(engine.memory.parents())
    assert stream.finish() is first
    assert tuple(engine.memory.parents()) == before
    assert len(before) > 1


def test_punctuation_retains_input_without_exhausting_its_possibilities(knowledge):
    stream = Engine(knowledge).begin()
    stream.feed("cup at kitchen.")
    assert not stream.executions
    assert not stream.engine.memory.heap.facts()
    assert not stream.engine.memory.branches
    before = tuple(stream.engine.memory.parents())
    stream.feed("cup")
    assert tuple(stream.engine.memory.parents()) == before
    assert any("cup" in repr(r.expression) for r in stream.interpretations)


@pytest.mark.parametrize(
    "text",
    [
        "cup move to kitchen",
        "red cup is light",
        "cup is not red",
        "red blue is silver",
    ],
)
def test_incremental_reuse_matches_uncached_compilation(knowledge, text):
    from slang_core.inference import apply_relation, compile_formation, interpret_all
    from slang_core.models.semantic import TurnProjections

    stream = Engine(knowledge).begin()
    stream.feed(text)
    # Compare cached and uncached meanings with the same relation factors.
    # The old compiler derived those factors from already-evaluated values.
    reference = tuple(
        apply_relation(reading, relation)
        for relation in stream.relations
        for reading in (
            compile_formation(
                relation.formation, TurnProjections(stream.engine.knowledge.space)
            )
            if relation.formation.complete
            else interpret_all((relation.formation,), stream.engine.knowledge.space)
        )
    )
    assert signatures(stream.interpretations) == signatures(reference)


def test_operator_is_not_compared_as_a_target_meaning(knowledge):
    stream = Engine(knowledge).begin()
    stream.feed("cup is red")
    assert any(r.requirements for r in stream.interpretations)
    assert all(
        comparison.left != "is"
        for reading in stream.interpretations
        for comparison in reading.comparisons
    )


def test_interpretations_carry_new_definitions_to_a_separate_memory(knowledge):
    from slang_core import execute
    from slang_core.implementations.storage import ConceptHeap
    from slang_core.models.memory import Memory

    source = Engine(knowledge)
    readings = source.interpret("cup at kitchen")
    destination = Memory(ConceptHeap(knowledge.concepts))
    result = execute(destination, readings)
    assert result.published
    assert destination.heap.introduced
    assert destination.heap.introduced.isdisjoint(knowledge.concepts)
    assert not source.memory.heap.stored_subjects()
    assert all(
        not destination.heap.space.concepts[name].attributes
        for name in destination.heap.introduced
    )
