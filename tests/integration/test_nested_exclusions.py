import pytest
from slang_core.models.common import NEGATED, UNION
from slang_core.models.relational import BoundOperation
from slang_language import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def test_unbound_and_bound_expressions_do_not_change_memory(engine):
    result = engine.interact("not red")
    assert any(
        r.expression == {BoundOperation(NEGATED, None, "color_value", "red")}
        for r in result.execution.readings
    )
    assert not result.execution.committed
    assert not engine.interact("not red cup").execution.committed
    assert engine.memory.heap.instances("cup") == ()


def test_conflict_is_local_to_each_matching_target(engine, execute_declared):
    from slang_core.models.semantic import Composition

    state = engine.memory
    heap = state.heap
    # Both red cups exist in the same initial world. Separate sentences do not
    # establish that premise: they can describe different worlds or concepts.
    with heap.temporary():
        subject = heap.create(Composition({"cup"}).modified("color_value", "red"))
        heap.commit(
            {
                ("cup", "color_value"): "red",
                (subject, "color_value"): "red",
                (subject, "location"): "kitchen",
            }
        )
    result = execute_declared(engine, "red cup is not red")
    assert result.exhaustive
    targets = ("cup", *heap.instances("cup"))
    selected = set()
    for local, _ in state.worlds():
        negatives = [
            s for s in targets if negative(heap, s, "color_value", local) == "red"
        ]
        assert len(negatives) <= 1
        if negatives:
            (target,) = negatives
            selected.add(target)
            assert heap.read(target, "color_value", local) is None
        for other in ("cup", subject):
            if other not in negatives:
                assert heap.read(other, "color_value", local) == "red"
        assert heap.read(subject, "location", local) == "kitchen"
    assert {"cup", subject} <= selected


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_nested_predicates_are_evaluated_from_inside_out(engine, depth):
    text = "not " * depth + "red"
    expected = NEGATED if depth % 2 else UNION
    assert any(
        r.expression == {BoundOperation(expected, None, "color_value", "red")}
        for r in engine.interpret(text)
    )
    result = engine.interact("cup is " + text)
    assert {
        e.kind for r in result.execution.readings if r.viable for e in r.operations
    } == {expected}
    assert engine.interact("cup what-color?").output == (
        "red" if depth % 2 == 0 else "unknown"
    )


def test_both_partitions_of_a_predicate_chain_survive(
    engine, declared, execute_declared
):
    (reading,) = declared(engine.interpret("not not red"))
    assert {(0, 1, 3), (0, 2, 3)} <= reading.formation.partitions
    # Span partitions belong to chart construction. An earlier executable
    # reading need not wait for every equivalent partition to be discovered.
    (formation,) = declared(engine.compose("cup is not not red"))
    assert {(2, 3, 5), (2, 4, 5)} <= formation.partitions
    result = execute_declared(engine, "cup is not not red")
    assert result.committed == {(("cup", "color_value"), "red")}


@pytest.mark.parametrize("word", ["red", "green", "blue"])
def test_color_noun_inherits_color_without_describing_itself(engine, word):
    heap = engine.memory.heap
    noun = word
    assert not heap.has_attribute(noun, "color_value")
    assert heap.read(f"{word}_property", "color_value") == word
    result = engine.interact(f"{word} is not {word}")
    assert result.termination == "end"
    assert heap.labels(noun) == {"color_value"}
    assert heap.read(noun, "color_value") is None
    assert "color_value" not in engine.knowledge.concepts[noun].attributes
    assert engine.interact(f"{word} what-color?").output == "unknown"


def test_color_nouns_do_not_resolve_a_symmetric_copula_by_word_order(engine):
    result = engine.interact("red is blue")
    assert result.execution.unresolved
    assert not result.execution.committed
    heap = engine.memory.heap
    assignments = {
        (
            heap.read("red", "color_value", local),
            heap.read("blue", "color_value", local),
        )
        for local, _ in engine.memory.worlds()
    }
    assert {("blue", None), (None, "red")} <= assignments
    assert ("blue", "red") not in assignments


@pytest.mark.parametrize("depth", [2, 4])
def test_repeated_involution_restores_replacement_including_inferred_axes(
    engine, depth
):
    prefix = "is " + "not " * depth + "at "
    for subject, value in [("dog", "red"), ("blue", "kitchen")]:
        result = engine.interact(subject + " " + prefix + value)
        assert result.execution.published
        assert any(
            engine.memory.heap.read(subject, "location", local) == value
            for local, _ in engine.memory.worlds()
        )
    assert "location" not in engine.knowledge.concepts["blue"].attributes


def test_both_signs_preserve_the_inherited_empty_axis(engine, declared_engine):
    engine = declared_engine(engine.knowledge)
    engine.interact("red cup at garden")
    heap = engine.memory.heap
    (subject,) = heap.instances("cup")
    assert heap.has_attribute(subject, "color_value")
    engine.interact("red cup is not red")

    worlds = engine.memory.snapshots(
        {(subject, "color_value"), (subject, "color_value")}
    )
    assert len(worlds) == 4
    for patch in worlds:
        local = dict(patch)
        removed = negative(heap, subject, "color_value", local) == "red"
        assert heap.has_attribute(subject, "color_value", local)
        assert heap.read(subject, "color_value", local) == (None if removed else "red")
    assert heap.read(subject, "location") == "garden"


def test_restored_assignment_uses_the_same_expression_during_formation(
    engine, declared
):
    (reading,) = declared(engine.interpret("not not at kitchen dog"))
    assert reading.viable
    assert reading.expression.attributes == {"location": {"kitchen": 1}}


def test_inherited_conflict_forks_once_before_memory_binding(tmp_path, declared_engine):
    import json
    import shutil

    from slang_core.models.memory import Presence

    world = tmp_path / "world"
    shutil.copytree("datasets/spatial-world", world)
    path = world / "core/concepts/objects.json"
    entries = json.loads(path.read_text())
    entries["cup"]["attributes"]["color_value"] = ["red"]
    path.write_text(json.dumps(entries))
    engine = declared_engine(load_knowledge(world))
    assert len(engine.interpret("not red cup")) == 2
    engine.interact("not red cup at garden")
    heap = engine.memory.heap
    assert len(engine.memory.branches) == 2
    signs = set()
    for local, _ in engine.memory.worlds():
        (subject,) = [s for s in heap.instances("cup") if (s, Presence()) in local]
        assert heap.read(subject, "location", local) == "garden"
        signs.add(
            (
                heap.read(subject, "color_value", local),
                negative(heap, subject, "color_value", local),
            )
        )
    assert signs == {("red", None), (None, "red")}


def negative(heap, subject, axis, local=None):
    from slang_core.models.memory import pack

    return pack(
        k for k, v in heap.field(subject, axis, local).coordinates.items() if v < 0
    )


def test_four_involutions_reach_memory_within_the_normal_request_budget(engine):
    from math import exp

    from slang_core.inference import SearchBudget

    result = engine.interact(
        "cup is not not not not red", budget=SearchBudget(max_steps=1000)
    )
    known = [
        r
        for r in result.execution.readings
        if BoundOperation(UNION, "cup", "color_value", "red") in r.operations
    ]
    assert known
    assert all(exp(r.log_prior) == 1 for r in known)
    assert any(
        engine.memory.heap.read("cup", "color_value", dict(p)) == "red"
        for p, _ in engine.memory.parents()
    )
    assert (
        engine.interact("cup what-color?", budget=SearchBudget(max_steps=1000)).output
        == "red"
    )
