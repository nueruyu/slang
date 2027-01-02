"""Indexes preserve model connections without offering unrelated pending results."""

from dataclasses import replace

from slang_core.models.relational import Shape, Slot
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import Concept
from slang_language.implementations.parsing._index import ShapeIndex


def formation(name, shape):
    return Formation(
        Occurrence(name, Concept(name), shape), (None,) * shape.slot_count, shape
    )


def test_pending_result_is_indexed_by_its_possible_shapes():
    atom = Shape("atom")
    specific = Shape("specific", parent=atom)
    modifier = Shape("modifier", declared_slots=(Slot("after", "specific"),), result=0)
    pending = formation("pending", modifier)
    shapes = {s.id: s for s in (atom, specific, modifier)}
    index = ShapeIndex({pending}, shapes=shapes)
    assert set(index.candidates("atom")) == {pending}
    assert set(index.candidates("specific")) == {pending}
    assert set(index.candidates("modifier")) == {pending}
    assert not index.candidates("unrelated")


def test_index_matches_binding_for_nested_and_shared_connections():
    atom = Shape("atom")
    modifier = Shape("modifier", declared_slots=(Slot("after", "atom"),), result=0)
    transform = Shape(
        "transform",
        parent=modifier,
        declared_slots=(
            Slot("after", "modifier", share_target=True),
            Slot("after", "atom"),
        ),
        result=1,
    )
    shapes = {s.id: s for s in (atom, modifier, transform)}
    target = formation("target", atom)
    pending = formation("pending", modifier)
    outer = formation("outer", transform)
    nodes = {
        target,
        pending,
        pending.bind(0, target),
        outer.bind(0, pending),
        outer.bind(0, pending).bind(1, target),
    }
    index = ShapeIndex(nodes, shapes=shapes)
    for required in (*shapes, "unrelated"):
        for shared in (False, True):
            parent = formation(
                "parent",
                Shape(
                    "parent",
                    declared_slots=(
                        Slot("after", required, share_target=shared),
                        Slot("after", "atom"),
                    ),
                    result=1,
                ),
            )
            for bound_target in (None, target):
                current = parent if bound_target is None else parent.bind(1, target)
                expected = {
                    n for n in nodes if current.bind(0, n, shapes=shapes) is not None
                }
                indexed = {
                    n
                    for n in index.candidates(required, share_target=shared)
                    if current.bind(0, n, shapes=shapes) is not None
                }
                assert indexed == expected
    closed = pending.bind(0, target)
    assert closed not in index.candidates("modifier")
    assert closed in index.candidates("modifier", share_target=True)


def test_packed_operands_have_the_same_connection_shapes():
    from slang_core.models.possibility import child_choices

    atom = Shape("atom")
    a = formation("a", atom)
    b = replace(a, source=replace(a.source, concept=Concept("b")))
    (packed,) = child_choices({a, b})
    index = ShapeIndex({packed})
    assert set(index.candidates("atom")) == {packed}
    assert not index.candidates("unrelated")
