from itertools import product

from slang_core.models.semantic import SemanticVector, evaluate


def test_arithmetic_is_unbounded_and_does_not_mutate_shared_operands():
    left = SemanticVector({"tone": 0.75, "size": 1})
    right = SemanticVector({"tone": 0.5, "other": 0.5})

    def result(expr):
        (value,) = evaluate(expr, left=left, right=right)
        return value.coordinates

    assert result(("add", "left", "right")) == {"tone": 1.25, "size": 1, "other": 0.5}
    assert result(("multiply", "left", "right")) == {"tone": 0.375}
    assert result(("add", "left", ("multiply", "right", -1))) == {
        "tone": 0.25,
        "size": 1,
        "other": -0.5,
    }
    assert left.coordinates["tone"] == 0.75


def _values(expr):
    return [
        v.coordinates.get("x", 0)
        for v in evaluate(expr, current=SemanticVector({"x": 1}))
    ]


def test_signed_operations_are_independent_of_union_grouping():
    for a, b, c in product((-1, -0.5, 0, 0.5, 1), repeat=3):
        expected = sorted({min(0, a, b, c), max(0, a, b, c)} - {0}) or [0]
        assert _values(("union", a, ("union", b, c))) == expected
        assert _values(("union", ("union", a, b), c)) == expected
        assert _values(("intersect", a, b)) == [sorted((a, b, 0))[1]]


def test_other_operations_do_not_inherit_sign_or_merge_paths():
    fork = ("union", 1, -1)
    assert _values(("add", fork, 2)) == [1, 3]
    assert _values(("multiply", fork, 0)) == [0, 0]
    assert _values(("union", 0.5, ("multiply", fork, -1))) == [1, -1, 0.5]


def test_axes_fork_independently():
    rows = evaluate(
        ("union", "left", "right"),
        left=SemanticVector({"a": 1, "b": -1}),
        right=SemanticVector({"a": -1, "b": 1}),
    )
    assert {tuple(row.coordinates.values()) for row in rows} == set(
        product((-1, 1), repeat=2)
    )


def test_retired_operator_names_are_rejected():
    import pytest
    from slang_core.models.common import formula

    for name in ("assign", "include", "remove", "clear", "subtract"):
        with pytest.raises(ValueError, match="semantic expression"):
            formula(name)


def test_slot_formula_is_independent_of_union_operand_order():
    from slang_core.models.common import UNION, formula

    assert formula(["union", "input", "current"]) == UNION


def test_reused_intermediate_keeps_one_choice_within_a_world():
    fork = ("union", 1, -1)
    assert _values(("add", fork, fork)) == [-2, 2]
    other = tuple(["union", 1, -1])
    assert sorted(_values(("add", fork, other))) == [-2, 0, 0, 2]


def test_selected_intermediate_is_not_reopened_by_an_outer_union():
    from slang_core.models.common import formula, substitute

    fork = ("union", 1, -1)
    expression = ("add", fork, ("union", fork, 0))
    for prepared in (expression, formula(expression), substitute(expression, input=0)):
        assert _values(prepared) == [-2, 2]
