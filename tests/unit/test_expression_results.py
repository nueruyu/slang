import pytest

from slang import Engine, load_knowledge
from slang.inference import Effect
from slang.semantic import Composition


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


RED = Composition("cup").modified("color_value", "red")


def test_predicate_application_consumes_a_modifier_without_rewriting_the_subject(
    engine,
):
    (expression,) = engine.interpret("red cup")
    assert expression.expression == RED and not expression.effects
    (statement,) = engine.interpret("cup is red")
    assert statement.expression is None
    assert statement.effects == (Effect("assign", "cup", "color_value", "red"),)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("red cup at kitchen", Effect("assign", RED, "location", "kitchen")),
        ("red cup where?", Effect("read", RED, "location")),
        ("red cup is blue", Effect("assign", RED, "color_value", "blue")),
        ("the red cup moved to garden", Effect("assign", RED, "location", "garden")),
    ],
)
def test_only_value_returning_scopes_can_be_modified(engine, text, expected):
    viable = [r for r in engine.interpret(text) if r.viable]
    assert viable and all(r.effects == (expected,) for r in viable)


def test_parent_requirements_see_projected_properties_but_not_operator_tokens(engine):
    from dataclasses import replace

    world = engine.knowledge
    bindings = dict(world.bindings)
    relation = bindings["at"]
    # Only the composed subject contributes this ancestor of color_value.
    bindings["at"] = replace(
        relation, operation=replace(relation.operation, requires=((0, "chromatic"),))
    )
    changed = Engine(replace(world, bindings=bindings))
    assert not any(r.viable for r in changed.interpret("cup at kitchen"))
    (valid,) = (r for r in changed.interpret("red cup at kitchen") if r.viable)
    (check,) = (q for q in valid.requirements if q.axis == "chromatic")
    assert check.observations == ((1, 1.0),)
    assert not any(r.viable for r in changed.interpret("not red cup at kitchen"))


def test_projected_levels_are_shared_without_conflating_equal_vector_names(
    engine, monkeypatch
):
    from slang.semantic import TurnProjections

    space = engine.knowledge.space
    blue = Composition("cup").modified("color_value", "blue")
    expected = space.abstraction_levels(RED.vector(space.concepts))
    calls = []
    project = space._project_once

    def counted(vector, *, retain_terminal):
        calls.append(vector)
        return project(vector, retain_terminal=retain_terminal)

    monkeypatch.setattr(space, "_project_once", counted)
    turn = TurnProjections(space)
    assert RED != blue
    for term in (RED, blue):
        for axis in ("color_value", "chromatic", "physical_object", "absent"):
            assert turn.observations(term, axis) == tuple(
                (depth, v.coordinates[axis])
                for depth, v in enumerate(expected)
                if axis in v.coordinates
            )
    assert calls == list(expected)


def test_compound_branch_comparison_uses_evaluated_meaning(engine):
    from slang.semantic import TurnProjections, branch_affinity

    space = engine.knowledge.space
    turn = TurnProjections(space)
    assert branch_affinity(space, "cup", "red", "color_value") is None
    assert branch_affinity(space, turn.vector(RED), "red", "color_value") == 1.0
