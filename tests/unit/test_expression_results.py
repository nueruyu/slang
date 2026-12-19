from dataclasses import replace

import pytest

from slang import Engine, load_knowledge
from slang.inference import Effect
from slang.semantic import Composition


@pytest.fixture(scope="module")
def engine():
    world = load_knowledge("datasets/spatial-world")
    bindings = dict(world.bindings)
    for key in ("red", "blue"):
        binding = bindings[key]
        bindings[key] = replace(
            binding, operation=replace(binding.operation, kind="compose")
        )
    return Engine(replace(world, bindings=bindings))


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
