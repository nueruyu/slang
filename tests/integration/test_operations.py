import pytest

from slang import Engine, load_knowledge
from slang.inference import Effect


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


@pytest.mark.parametrize(
    "text",
    [
        "cup move to dog",
        "garden move to kitchen",
        "cup move to garden to kitchen",
        "cup move from garden from kitchen",
    ],
)
def test_complete_but_unsupported_operations(engine, text):
    readings = engine.interpret(text)
    assert readings and not any(r.score for r in readings)


def test_read_only_composition_preserves_both_scopes(engine):
    readings = engine.interpret("red cup at kitchen")
    assert len(readings) == 2
    for reading in readings:
        assert set(reading.effects) == {
            Effect("assign", "cup", "color_value", "red"),
            Effect("assign", "cup", "location", "kitchen"),
        }
    assert engine.memory.context(10) == ()


@pytest.mark.parametrize("phrase", ["from garden to kitchen", "to kitchen from garden"])
def test_role_binding_is_independent_of_word_order(engine, phrase):
    (reading,) = engine.interpret(f"dog moves cup {phrase}")
    assert reading.score > 0
    assert reading.effects == (Effect("assign", "cup", "location", "kitchen"),)


def test_copula_and_redirection_do_not_write_operator_tokens(engine):
    for text, axis in [
        ("fish is at river", "location"),
        ("fish belongs in river", "home_relation"),
    ]:
        readings = [r for r in engine.interpret(text) if r.score]
        assert readings
        assert all(
            r.effects == (Effect("assign", "fish", axis, "river"),) for r in readings
        )


def test_explicit_predicate_checks_its_source_before_shared_target_binding(engine):
    reading, = [r for r in engine.interpret("ball color blue") if r.score]
    assert reading.effects == (Effect("assign", "ball_sphere", "color_value", "blue"),)
