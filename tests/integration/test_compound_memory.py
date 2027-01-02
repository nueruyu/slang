"""Compound memory, with explicit lexical premises for operation-only fixtures."""

import pytest
from slang_core.models.common import NEGATED, UNION
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Composition
from slang_language import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


@pytest.fixture
def known_engine(declared_engine):
    return declared_engine(load_knowledge("datasets/spatial-world"))


def test_expression_alone_does_not_write_or_retain_a_subject(known_engine):
    known_engine.interact("cup is blue")
    heap = known_engine.memory.heap
    result = known_engine.interact("red cup")
    assert not result.execution.committed
    assert result.execution.readings[0].expression == Composition(
        frozenset({"cup"})
    ).modified("color_value", "red")
    assert known_engine.interact("red cup where?").output == "unknown"
    assert heap.instances("cup") == ()
    assert known_engine.interact("cup what-color?").output == "blue"


def test_evaluating_a_question_cannot_allocate_a_missing_compound(known_engine):
    known_engine.interact("red cup at kitchen")
    heap = known_engine.memory.heap
    before = heap.instances("cup")
    query = known_engine.interact("blue cup where?")
    assert {c.value for c in query.execution.candidates} == {"kitchen", None}
    assert not query.execution.committed
    assert known_engine.interact("blue cup at garden?").output == "unknown"
    assert heap.instances("cup") == before


def test_modifiers_are_preserved_through_transfer_and_implicit_roles(known_engine):
    known_engine.interact("dog moves red cup to garden")
    known_engine.interact("blue cup moved to kitchen")
    # The preferred reading is measured in challenge/reference.json.
    # Reusing the subject and introducing a second one must both be possible.
    old, new = known_engine.memory.heap.instances("cup")
    heap = known_engine.memory.heap
    outcomes = {}
    for local, weight in known_engine.memory.worlds():
        original = heap.read(old, "location", local)
        outcomes[original] = heap.read(new, "location", local)
        assert heap.matches(heap.read(old, "color_value", local), "red")
        blue = new if original == "garden" else old
        assert heap.matches(heap.read(blue, "color_value", local), "blue")
    assert outcomes == {"garden": "kitchen", "kitchen": None}
    red = known_engine.interact("red cup where?").execution
    assert {c.value for c in red.candidates} == set(outcomes) | {None}
    assert known_engine.interact("blue cup where?").output == "kitchen"


def test_modifier_order_and_selective_negation(known_engine):
    from slang_core import execute
    from slang_core.models.common import NEGATED
    from slang_core.models.possibility import Interpretation
    from slang_core.models.relational import BoundOperation

    expressions = [
        known_engine.interpret(text)[0].expression
        for text in ("red blue cup", "blue red cup")
    ]
    assert expressions[0] == expressions[1]
    assert expressions[0].labels == {"cup"}
    assert expressions[0].properties == {
        ("color_value", "blue"),
        ("color_value", "red"),
    }
    # Fix the individual for the arithmetic check. Whether another description
    # denotes that individual is covered by the separate concept-selection tests.
    state = known_engine.memory
    heap = state.heap
    with heap.temporary():
        subject = heap.create(expressions[0])
        heap.commit(
            {
                (subject, "color_value"): frozenset({"red", "blue"}),
                (subject, "location"): "kitchen",
            }
        )
    result = execute(
        state,
        (Interpretation.of(BoundOperation(NEGATED, subject, "color_value", "red")),),
    )
    assert result.exhaustive
    colors = []
    for local, _ in state.worlds():
        colors.append(dict(heap.field(subject, "color_value", local).coordinates))
        assert heap.read(subject, "location", local) == "kitchen"
    assert sorted(colors, key=lambda c: c["red"]) == [
        {"red": -1, "blue": 1},
        {"red": 1, "blue": 1},
    ]
    assert not heap.has_facts("cup")


@pytest.mark.parametrize(
    "text,operation",
    [
        ("cup is red", BoundOperation(UNION, "cup", "color_value", "red")),
        ("cup is at kitchen", BoundOperation("input", "cup", "location", "kitchen")),
        ("cup moved to garden", BoundOperation("input", "cup", "location", "garden")),
        ("cup is not red", BoundOperation(NEGATED, "cup", "color_value", "red")),
    ],
)
def test_predicates_bind_the_declared_operation(engine, declared, text, operation):
    readings = [r for r in declared(engine.interpret(text)) if r.viable]
    assert readings
    assert {r.operations for r in readings} == {(operation,)}


def test_negation_applies_only_to_selected_subject(known_engine):
    state = known_engine.memory
    both = frozenset({"red", "blue"})
    key = ("cup", "color_value")
    state.publish([{key: both}])
    known_engine.interact("not red cup at kitchen")
    query = known_engine.interact("not red cup what-color?")
    assert {c.value for c in query.execution.candidates} == {"blue", both, None}
    (fresh,) = state.heap.instances("cup")
    keys = {key, (fresh, "location"), ("cup", "location"), (fresh, "color_value")}
    assert {
        (
            state.heap.read(*key, dict(p)),
            dict(p)["cup", "location"],
            dict(p)[fresh, "location"],
            state.heap.read(fresh, "color_value", dict(p)),
        )
        for p in state.snapshots(keys)
    } == {
        (both, None, "kitchen", None),
        ("blue", "kitchen", None, None),
        (both, "kitchen", None, None),
    }


def test_reference_never_materializes_a_sibling_worlds_subject(known_engine):
    known_engine.infer("light cup at garden")
    known_engine.infer("cup at school")
    memory = known_engine.memory
    instances = memory.heap.instances("cup")
    assert len(instances) == 2
    keys = {(s, "location") for s in (*instances, "cup")}
    worlds = tuple(memory.weighted_snapshots(keys))
    # Each sibling has its own candidate and the fresh alternative.
    assert len(worlds) == 4
    for patch, weight in worlds:
        local = dict(patch)
        assert sum(local[i, "location"] is not None for i in instances) == 1
        (subject,) = [s for s in instances if local[s, "location"] is not None]
        # Neither the light reading nor the location refines the cup ID.
        reuse = 0.95
        assert weight.weight == pytest.approx(
            0.5 * (reuse if local[subject, "location"] == "school" else 1 - reuse)
        )
