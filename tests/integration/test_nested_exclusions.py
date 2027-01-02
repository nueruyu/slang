import pytest
from slang_core.common import NEGATED, UNION
from slang_core.inference import BoundOperation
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


def test_negative_query_retains_a_blue_cup_without_explicit_negation(engine):
    engine.interact("cup at kitchen")
    engine.interact("cup is blue")
    before = engine.memory.branches
    result = engine.interact("not red cup where?")
    assert engine.memory.branches is before
    assert {c.value for c in result.execution.candidates} == {"kitchen", None}
    assert all(c.weight > 0 for c in result.execution.candidates)
    assert not engine.interact("cup is not red").execution.committed
    assert engine.interact("cup what-color?").output == "blue"


def test_conflict_is_local_to_each_matching_target(engine, execute_declared):
    from slang_core.semantic import Composition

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
    result = execute_declared(engine, "cup is not not red")
    assert {(2, 3, 5), (2, 4, 5)} <= result.readings[0].formation.partitions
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


def test_negative_evidence_remains_queryable_after_conflicting_input(engine):
    engine.interact("cup at garden")
    engine.interact("cup is blue")

    def location_weight():
        result = engine.interact("not red cup where?")
        return max(c.weight for c in result.execution.candidates if c.value == "garden")

    unrelated = location_weight()
    engine.interact("cup is not red")
    excluded = location_weight()
    assert engine.interact("cup what-color?").output == "blue"
    engine.interact("cup is red")
    # After the conflict, the earlier explicit exclusion still supports some
    # histories. Its weight need not fall below the pre-exclusion query.
    assert 0 < location_weight() < excluded
    assert unrelated < excluded


def test_negative_filter_keeps_branch_specific_targets(engine):
    engine.interact("red cup at kitchen")
    engine.interact("blue cup at garden")
    engine.interact("cup is not red")
    result = engine.interact("not red cup where?")
    assert {c.value for c in result.execution.candidates} == {"kitchen", "garden", None}


def test_direct_input_supplies_the_whole_field(engine, declared_engine):
    engine = declared_engine(engine.knowledge)

    heap = engine.memory.heap
    engine.interact("cup at kitchen")
    engine.interact("cup is not at garden")
    removed = "location"

    def pairs():
        subjects = ("cup", *heap.instances("cup"))
        keys = {(s, k) for s in subjects for k in ("location", removed)}
        return [
            {
                s: (
                    heap.read(s, "location", dict(p)),
                    negative(heap, s, removed, dict(p)),
                )
                for s in subjects
            }
            for p in engine.memory.snapshots(keys)
        ]

    assert all(sum(r == "garden" for _, r in world.values()) == 1 for world in pairs())
    engine.interact("cup at garden")
    for world in pairs():
        (removal,) = [r for v, r in world.values() if v == "garden"]
        assert removal is None
    assert engine.interact("cup where?").output == "garden"


def test_inherited_conflict_forks_once_before_memory_binding(tmp_path, declared_engine):
    import json
    import shutil

    from slang_core.memory import Presence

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
    from slang_core.memory import pack

    return pack(
        k for k, v in heap.field(subject, axis, local).coordinates.items() if v < 0
    )
