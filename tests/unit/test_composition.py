import pytest

from slang.semantic import Operation, ResultKind, Shape, Slot


def test_operation_result_is_independent_of_lexical_names():
    shape = Shape("f", declared_slots=(Slot("after", "x"),), result=0)
    op = Operation("compose", 0, "axis")
    op.validate(shape, {"axis"})
    assert op.result_kind is ResultKind.EXPRESSION
    assert Operation("negate").result_kind is ResultKind.EXPRESSION
    assert Operation("apply").result_kind is ResultKind.STATEMENT
    assert Operation("assign").result_kind is ResultKind.STATEMENT
    assert Operation("read").result_kind is ResultKind.QUERY
    assert Operation("bind").result_kind is ResultKind.ROLE
    with pytest.raises(ValueError, match="Composition"):
        op.validate(Shape("f", declared_slots=shape.slots), {"axis"})
