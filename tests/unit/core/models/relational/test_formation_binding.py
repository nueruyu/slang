"""Connection validity survives shared targets and incremental completion."""

from dataclasses import replace

import pytest
from slang_core.models.relational import Shape, Slot
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import Concept


def node(name, shape):
    return Formation(
        Occurrence(name, Concept(name), shape), (None,) * shape.slot_count, shape
    )


@pytest.fixture
def parts():
    point = Shape("point")
    property_shape = Shape(
        "property", declared_slots=(Slot("after", "point"),), result=0
    )
    transform = Shape(
        "transform",
        parent=property_shape,
        declared_slots=(
            Slot("after", "property", share_target=True),
            Slot("after", "point"),
        ),
        result=1,
    )
    return (
        node("a", point),
        node("b", point),
        node("value", property_shape),
        node("operator", transform),
    )


def test_bound_property_keeps_its_connection_contract(parts):
    a, _, value, operator = parts
    inner_first = operator.bind(0, value).bind(1, a)
    target_first = operator.bind(1, a).bind(0, value)
    assert inner_first == target_first
    assert inner_first.complete
    assert inner_first.is_valid()
    assert inner_first.exposed == a.shape
    # A closed child remains a property in this shared-target connection.
    rebuilt = operator.bind(0, value.bind(0, a)).bind(1, a)
    assert rebuilt == inner_first
    assert rebuilt.is_valid()


def test_shared_targets_cannot_disagree(parts):
    a, b, value, operator = parts
    invalid = replace(operator, arguments=(value.bind(0, a), b))
    assert invalid.complete
    assert not invalid.is_valid()
    assert operator.bind(1, b).bind(0, value.bind(0, a)) is None


def test_replacing_a_target_updates_shared_uses_without_mutating_the_old_tree(parts):
    a, b, value, operator = parts
    original = operator.bind(0, value).bind(1, a)
    changed = original.replace_argument(1, b)
    assert changed.arguments[0].arguments[0] == b
    assert changed.arguments[1] == b
    assert changed.is_valid()
    assert original.arguments[0].arguments[0] == a
    assert original.is_valid()


def test_pending_result_is_valid_but_not_complete(parts):
    a, _, value, _ = parts
    container = node(
        "container", Shape("container", declared_slots=(Slot("after", "point"),))
    )
    shapes = {"point": a.shape}
    pending = container.bind(0, value, shapes=shapes)
    assert pending is not None
    assert pending.is_valid(shapes=shapes)
    assert not pending.complete
    finished = pending.replace_argument(0, value.bind(0, a), shapes=shapes)
    assert finished.complete and finished.is_valid()
    wrong = node("wrong", Shape("other"))
    assert value.bind(0, wrong, shapes=shapes) is None
    assert container.bind(0, wrong, shapes=shapes) is None


def test_nested_shared_connections_use_one_binding_rule(parts):
    a, b, value, operator = parts
    inner = operator.bind(0, value)
    outer = (
        replace(operator, source=replace(operator.source, key="outer"))
        .bind(0, inner)
        .bind(1, a)
    )
    assert outer.is_valid()
    changed = outer.replace_argument(1, b)
    assert changed.is_valid()
    assert changed.arguments[0].arguments[0].arguments[0] == b


def test_bound_result_does_not_match_its_operation_without_target_sharing(parts):
    a, _, value, _ = parts
    consumer = node(
        "consumer", Shape("consumer", declared_slots=(Slot("after", "property"),))
    )
    assert consumer.bind(0, value) is not None
    assert consumer.bind(0, value.bind(0, a)) is None


def test_pending_result_inherits_its_declared_shape():
    broad = Shape("broad")
    narrow = Shape("narrow", parent=broad)
    value = node(
        "value", Shape("modifier", declared_slots=(Slot("after", "narrow"),), result=0)
    )
    consumer = node(
        "consumer", Shape("consumer", declared_slots=(Slot("after", "broad"),))
    )
    shapes = {"narrow": narrow, "broad": broad}
    pending = consumer.bind(0, value, shapes=shapes)
    assert pending.is_valid(shapes=shapes)
    assert not pending.complete
    finished = pending.bind_path((0, 0), node("target", narrow), shapes=shapes)
    assert finished.complete and finished.is_valid()


def test_packed_operands_preserve_validation(parts):
    from slang_core.models.possibility import child_choices, expand_choices

    a, b, value, _ = parts
    (packed,) = child_choices(
        {a, replace(b, source=replace(b.source, key=a.source.key))}
    )
    container = node(
        "container", Shape("container", declared_slots=(Slot("after", "point"),))
    )
    bound = container.bind(0, packed)
    assert bound.complete and bound.is_valid()
    expanded = tuple(expand_choices(bound))
    assert len(expanded) == 2
    assert all(item.is_valid() for item in expanded)


def test_shared_target_propagates_through_packed_operands(parts):
    from slang_core.models.possibility import child_choices

    a, b, value, operator = parts
    other = replace(value, source=replace(value.source, concept=Concept("other")))
    (packed,) = child_choices([value.bind(0, a), other.bind(0, a)])
    inner = replace(operator, arguments=(packed, a))
    assert inner.is_valid()
    changed = inner.replace_argument(1, b)
    assert changed.is_valid()
    assert {n.arguments[0] for n in changed.arguments[0].alternatives} == {b}
    assert {n.arguments[0] for n in packed.alternatives} == {a}
    assert operator.bind(1, b).bind(0, packed) is None
