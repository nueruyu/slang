"""Additional examples distinguish ownership hypotheses without tuning scores."""

from dataclasses import replace

import pytest
from slang_core import new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.memory import Memory, Parents
from slang_core.models.semantic import Concept, SemanticSpace
from slang_language import Engine, load_knowledge
from slang_language.language import LexicalSense, Lexicon


@pytest.fixture
def knowledge():
    base = load_knowledge("datasets/spatial-world")
    # These test-only categories give the third example known possible parents.
    # Each distractor differs in one relevant way: missing color, missing location,
    # or unnecessary specialization despite an exact observed weight value.
    concepts = (
        Concept("weighable_object", {"physical_object"}, attributes={"weight": set()}),
        Concept(
            "luminous_object", {"physical_object"}, attributes={"brightness": set()}
        ),
        Concept("weighable_location", {"location"}, attributes={"weight": set()}),
        Concept(
            "colored_weight",
            {"entity"},
            attributes={"color_value": set(), "weight": set()},
        ),
        Concept(
            "specific_weighable",
            {"weighable_object"},
            attributes={"weight": {"light_weight"}},
        ),
    )
    return replace(
        base,
        space=SemanticSpace((*base.concepts.values(), *concepts)),
        # Disambiguate only the controlled example; the light test retains all senses.
        lexicon=Lexicon(
            dict(base.lexicon.entries)
            | {
                "lightweight": (LexicalSense("light_weight_property", 1),),
            }
        ),
    )


def _parents(engine, name):
    return {
        frozenset(dict(patch)[name, Parents()])
        for patch, _ in engine.memory.parents()
        if (name, Parents()) in dict(patch)
    }


def _observed_axes(engine, name, local):
    heap = engine.memory.heap
    return {
        axis
        for subject in {name, *heap.instances(name)}
        for axis in heap.observations(subject, local)
    }


@pytest.mark.parametrize("cached", [False, True])
def test_three_examples_retain_partial_owners_and_exclude_redundant_descendants(
    knowledge, cached
):
    heap = ConceptHeap(knowledge.concepts)
    memory = new_memory(heap) if cached else Memory(heap)
    engine = Engine(knowledge, memory)
    engine.infer("unseen move to kitchen")
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    assert _parents(engine, name) == {
        frozenset({"physical_object"}),
        frozenset({"location"}),
        frozenset(),
    }

    engine.infer("unseen is red")
    assert {
        frozenset({"physical_object"}),
        frozenset({"location"}),
        frozenset(),
    } <= _parents(engine, name)

    engine.infer("unseen is lightweight")
    assert {
        frozenset({"weighable_object"}),
        frozenset({"physical_object"}),
        frozenset({"location"}),
        frozenset({"weighable_location"}),
        frozenset({"colored_weight"}),
        frozenset(),
    } <= _parents(engine, name)
    assert frozenset({"specific_weighable"}) not in _parents(engine, name)
    assignments = set()
    for patch, support in memory.parents():
        assert _observed_axes(engine, name, dict(patch)) == {
            "location",
            "color_value",
            "weight",
        }
        owners = tuple(
            next(
                subject
                for subject in {name, *heap.instances(name)}
                if axis in heap.observations(subject, dict(patch))
            )
            for axis in ("location", "color_value", "weight")
        )
        individuals = list(dict.fromkeys(owners))
        assignments.add(tuple(individuals.index(subject) for subject in owners))
        assert len(support.evidence) == 3
    assert assignments == {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)}
    before = memory.branches
    assert engine.interact("unseen where").output == "kitchen"
    assert engine.interact("unseen what-color").output == "red"
    assert memory.branches is before
    assert not engine.knowledge.concepts[name].attributes
    assert not engine.knowledge.concepts[name].labels


def test_ambiguous_example_keeps_weight_and_brightness_in_separate_worlds(knowledge):
    engine = Engine(knowledge)
    engine.infer("unseen move to kitchen")
    engine.infer("unseen is red")
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    engine.infer("unseen is light")
    assert {
        frozenset({"weighable_object"}),
        frozenset({"luminous_object"}),
        frozenset(),
    } <= _parents(engine, name)
    alternatives = set()
    for patch, _ in engine.memory.parents():
        local = dict(patch)
        axes = _observed_axes(engine, name, local)
        assert axes in (
            {"location", "color_value", "weight"},
            {"location", "color_value", "brightness"},
        )
        expected = "weighable_object" if "weight" in axes else "luminous_object"
        for parent in local[name, Parents()]:
            assert (
                axes
                & knowledge.concepts[parent]
                .resolved_attributes(knowledge.concepts)
                .keys()
            )
        alternatives.add(expected)
    assert alternatives == {"weighable_object", "luminous_object"}
    assert engine.interact("unseen where").output == "kitchen"
    assert engine.interact("unseen what-color").output == "red"


def test_no_sufficient_parent_keeps_the_observed_attributes_without_a_false_match():
    base = load_knowledge("datasets/spatial-world")
    engine = Engine(
        replace(
            base,
            lexicon=Lexicon(
                dict(base.lexicon.entries)
                | {
                    "lightweight": (LexicalSense("light_weight_property", 1),),
                }
            ),
        )
    )
    for text in ("unseen move to kitchen", "unseen is red", "unseen is lightweight"):
        assert engine.infer(text).execution.published
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    assert {
        frozenset({"physical_object"}),
        frozenset({"location"}),
        frozenset(),
    } <= _parents(engine, name)
    for patch, _ in engine.memory.parents():
        assert _observed_axes(engine, name, dict(patch)) == {
            "location",
            "color_value",
            "weight",
        }
    # The data has no owner of all three axes. Partial explanations survive.
    # Keep both answer targets visible; this is not a unique-ranking assertion.
    for question, value in [("unseen where", "kitchen"), ("unseen what-color", "red")]:
        result = engine.interact(question)
        assert any(c.value == value for c in result.execution.candidates)
        assert any(c.value is None for c in result.execution.candidates)


@pytest.mark.parametrize(
    "examples",
    [
        ("unseen is red", "unseen is lightweight", "unseen move to kitchen"),
        ("unseen is lightweight", "unseen move to kitchen", "unseen is red"),
    ],
)
def test_different_example_orders_reach_the_same_parent_and_retrieve_values(
    knowledge, examples
):
    engine = Engine(knowledge)
    for text in examples:
        assert engine.infer(text).execution.published
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    assert {
        frozenset({"weighable_object"}),
        frozenset({"physical_object"}),
        frozenset({"location"}),
        frozenset({"weighable_location"}),
        frozenset({"colored_weight"}),
        frozenset(),
    } <= _parents(engine, name)
    assert frozenset({"specific_weighable"}) not in _parents(engine, name)
    assert engine.interact("unseen where").output == "kitchen"
    assert engine.interact("unseen what-color").output == "red"


def test_another_color_example_does_not_claim_an_additional_attribute(knowledge):
    engine = Engine(knowledge)
    engine.infer("unseen move to kitchen")
    engine.infer("unseen is red")
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    expected = _parents(engine, name)
    engine.infer("unseen is blue")
    assert _parents(engine, name) == expected
    assert {
        frozenset({"physical_object"}),
        frozenset({"location"}),
        frozenset(),
    } <= expected
    axes = [
        _observed_axes(engine, name, dict(patch))
        for patch, _ in engine.memory.parents()
    ]
    # A world may interpret the examples as different concepts. No world gains
    # a new axis merely because another value of color was observed.
    assert all(observed <= {"location", "color_value"} for observed in axes)
    assert {"location", "color_value"} in axes


@pytest.mark.parametrize("cached", [False, True])
def test_unknown_learning_and_later_reuse(cached):
    knowledge = load_knowledge("datasets/spatial-world")
    heap = ConceptHeap(knowledge.concepts)
    state = new_memory(heap) if cached else Memory(heap)
    engine = Engine(knowledge, state)
    engine.infer("unseen move to kitchen")
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    assert {
        tuple(dict(p)[name, Parents()])
        for p, _ in state.parents()
        if (name, Parents()) in dict(p)
    } == {
        ("physical_object",),
        ("location",),
        (),
    }
    before = state.branches
    result = engine.interact("unseen where")
    assert result.output == "kitchen"
    assert state.branches is before
    assert any(c.value is None for c in result.execution.candidates)

    engine.infer("unseen is red")
    assert {("physical_object",), ("location",), ("red_property",), ()} <= {
        tuple(dict(p)[name, Parents()])
        for p, _ in state.parents()
        if (name, Parents()) in dict(p)
    }
    assert engine.interact("unseen where").output == "kitchen"
    assert engine.interact("unseen what-color").output == "red"
    assert not engine.knowledge.concepts[name].labels
    assert not engine.knowledge.concepts[name].attributes
    # The same-word/new-individual interpretation remains alongside reuse.
    (other,) = heap.instances(name)
    worlds = [dict(p) for p, _ in state.parents()]
    assert any(heap.read(name, "color_value", p) == "red" for p in worlds)
    assert any(heap.read(other, "color_value", p) == "red" for p in worlds)
