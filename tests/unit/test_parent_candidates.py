import pytest
from slang_core.inference import BoundOperation, Interpretation, execute
from slang_core.memory import ConceptHeap, Memory, Parents, new_memory
from slang_core.semantic import Concept, SemanticSpace, parent_candidates
from slang_language import Engine, load_knowledge


def test_broadest_owners_include_inherited_attributes_and_keep_incomparable_parents():
    concepts = [
        Concept("position"),
        Concept("color"),
        Concept("other"),
        Concept("entity", scale=0.5),
        Concept("spatial", {"entity"}, attributes={"position": set()}, scale=0.5),
        Concept("object", {"spatial"}, attributes={"color": set()}, scale=0.5),
        Concept("cup", {"object"}),
        Concept("image", {"entity"}, attributes={"position": set(), "color": set()}),
    ]
    space = SemanticSpace(concepts)
    assert parent_candidates(space, {"position"}) == ("image", "spatial")
    assert parent_candidates(space, {"position", "color"}) == (
        "image",
        "object",
        "spatial",
    )
    assert parent_candidates(space, {"other"}) == ()
    assert parent_candidates(space, set()) == ()


def test_value_agreement_uses_the_existing_semantic_comparison():
    from dataclasses import replace

    from slang_core.scoring import Comparison
    from slang_core.semantic import Composition, TurnProjections

    concepts = [
        Concept("color", scale=0.5),
        Concept("red", {"color"}),
        Concept("red_parent", attributes={"color": {"red": 1}}),
        Concept("negative_parent", attributes={"color": {"red": -1}}),
    ]
    heap = ConceptHeap({c.id: c for c in concepts})
    heap.introduce(["x"])
    state = new_memory(heap)
    reading = replace(
        Interpretation.of(BoundOperation("input", "x", "color", "red")),
        comparisons=Comparison.connection(
            TurnProjections(heap.space),
            Composition(set(), attributes={"color": {"red": 1}}),
            "x",
        ),
    )
    execute(state, (reading,))
    weights = {tuple(dict(p)["x", Parents()]): s.weight for p, s in state.parents()}
    assert weights["red_parent",] > weights["negative_parent",] > weights[()]
    assert heap.space.concepts["x"].labels == set()


@pytest.mark.parametrize("cached", [False, True])
def test_different_readings_infer_parents_only_from_their_own_fields(cached):
    concepts = [
        Concept("axis_a"),
        Concept("axis_b"),
        Concept("value"),
        Concept("a", attributes={"axis_a": set()}),
        Concept("b", attributes={"axis_b": set()}),
        Concept("both", {"a", "b"}),
    ]
    heap = ConceptHeap({c.id: c for c in concepts})
    heap.introduce(["x"])
    state = new_memory(heap) if cached else Memory(heap)
    execute(
        state,
        (
            Interpretation.of(BoundOperation("input", "x", "axis_a", "value")),
            Interpretation.of(BoundOperation("input", "x", "axis_b", "value")),
        ),
    )
    for patch, _ in state.parents():
        local = dict(patch)
        axes = set(heap.observations("x", local))
        parents = local["x", Parents()]
        assert parents <= ({"a"} if axes == {"axis_a"} else {"b"})
        assert axes in ({"axis_a"}, {"axis_b"})
        assert "both" not in parents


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


def test_inferred_attributes_do_not_become_new_observations():
    knowledge = load_knowledge("datasets/spatial-world")
    engine = Engine(knowledge)
    engine.infer("unseen move to kitchen")
    heap = engine.memory.heap
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    for patch, _ in engine.memory.parents():
        local = dict(patch)
        if not heap.observations(name, local):
            assert (name, Parents()) not in local
            continue
        assert set(heap.observations(name, local)) == {"location"}
        if local[name, Parents()] == {"physical_object"}:
            assert heap.has_attribute(name, "color_value", local)
    engine.infer("unseen move to garden")
    assert {
        tuple(dict(p)[name, Parents()])
        for p, _ in engine.memory.parents()
        if (name, Parents()) in dict(p)
    } == {
        ("physical_object",),
        ("location",),
        (),
    }


def test_parent_hypotheses_change_resolution_without_changing_the_formula():
    from slang_core.semantic import TurnProjections, match_terms

    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.infer("unseen move to kitchen")
    heap = engine.memory.heap
    name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
    for patch, _ in engine.memory.parents():
        local = dict(patch)
        space = heap.space_for(local)
        fit = match_terms(TurnProjections(space), name, name)
        assert fit.score == 1
        assert fit.specificity == 1


def test_reference_cache_distinguishes_parent_hypotheses_with_identical_facts():
    from slang_core.inference._concept_lookup import ConceptLookup

    knowledge = load_knowledge("datasets/spatial-world")
    results = []
    for memory in (Memory, new_memory):
        heap = ConceptHeap(knowledge.concepts)
        state = memory(heap)
        engine = Engine(knowledge, state)
        engine.infer("unseen move to kitchen")
        name = engine.knowledge.lexicon.lookup("unseen")[0].concept_id
        choices = ConceptLookup(state)
        worlds = [dict(p) for p, _ in state.parents()]
        results.append(
            [dict(choices.contributions("cup", local)).get(name) for local in worlds]
        )
    assert results[0] == pytest.approx(results[1])
    assert len(set(results[0])) > 1


def test_query_axes_are_scored_in_the_same_world_as_the_inferred_parent():
    from dataclasses import replace
    from math import exp

    from slang_core.scoring import Comparison
    from slang_core.semantic import Composition, TurnProjections, match_terms

    concepts = [
        Concept("root", scale=0.5),
        Concept("a", {"root"}, scale=0.5),
        Concept("b", {"root"}, scale=0.5),
        Concept("left"),
        Concept("right"),
        Concept("first"),
        Concept("second"),
    ]
    heap = ConceptHeap({c.id: c for c in concepts})
    heap.introduce(["x"])
    state = new_memory(heap)
    with heap.temporary():
        subject = heap.create(Composition({"x"}))
        heap.commit({(subject, "left"): "first", (subject, "right"): "second"})
    state.publish(
        [{("x", Parents()): frozenset({"a"})}, {("x", Parents()): frozenset({"b"})}]
    )
    readings = tuple(
        replace(
            Interpretation.of(BoundOperation("read", subject, axis)),
            comparisons=Comparison.connection(TurnProjections(heap.space), parent, "x"),
        )
        for axis, parent in [("left", "a"), ("right", "b")]
    )
    expected = []
    for local, _ in state.worlds():
        projections = TurnProjections(heap.space_for(local))
        scores = [
            exp(match_terms(projections, p, "x").contribution) for p in ("a", "b")
        ]
        expected.extend(s / sum(scores) / 2 for s in scores)
    result = execute(state, readings)
    assert result.answer is None
    assert sorted(c.weight for c in result.candidates) == pytest.approx(
        sorted(expected)
    )
    assert len(result.candidates) == 4


@pytest.mark.parametrize("cached", [False, True])
def test_no_existing_parent_is_required_for_learning_and_later_reuse(cached):
    concepts = {
        name: Concept(name) for name in ("axis", "value", "second_axis", "second_value")
    }
    heap = ConceptHeap(concepts)
    heap.introduce(["x"])
    state = new_memory(heap) if cached else Memory(heap)
    first = execute(
        state, (Interpretation.of(BoundOperation("input", "x", "axis", "value")),)
    )
    assert first.published
    assert {
        tuple(heap.field("x", Parents(), dict(p)).coordinates)
        for p, _ in state.parents()
    } == {()}
    query = (Interpretation.of(BoundOperation("read", "x", "axis")),)
    assert execute(state, query).answer == "value"
    execute(
        state,
        (
            Interpretation.of(
                BoundOperation("input", "x", "second_axis", "second_value")
            ),
        ),
    )
    assert execute(state, query).answer == "value"
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", "x", "second_axis")),)
        ).answer
        == "second_value"
    )
    assert not heap.space.concepts["x"].labels
    assert not heap.space.concepts["x"].attributes
    # The high-scoring reuse alternative must not erase the fresh-individual one.
    assert heap.instances("x")
