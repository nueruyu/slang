import pytest

from slang import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


@pytest.mark.parametrize(
    "text",
    [
        "is cup red?",
        "cup is red?! ",
        "cup where what-color?",
        "red blue cup",
        "blue red cup",
    ],
)
def test_unsupported_turn_cannot_supply_an_answer_or_change_state(engine, text):
    engine.interact("cup is white")
    engine.interact("cup at bank")
    state = engine.memory.state(engine.knowledge)
    before = state.pending
    result = engine.interact(text)
    assert result.output == "unknown"
    assert not result.execution.committed
    assert state.pending == before
    assert engine.interact("cup what-color?").output == "white"


def test_modifier_requires_positive_evidence(engine):
    engine.interact("cup at garden")
    assert engine.interact("red cup where?").output == "unknown"
    engine.interact("cup is blue")
    assert engine.interact("red cup where?").output == "unknown"
    assert engine.interact("blue cup where?").output == "garden"


def test_confirmation_of_one_sense_preserves_consensus(engine):
    engine.interact("mouse is white")
    assert engine.interact("mouse what-color?").output == "white"
    engine.interact("computer-mouse is white")
    assert engine.interact("mouse what-color?").output == "white"


def test_multiple_attributes_do_not_collapse_to_one_known_value(engine):
    engine.interact("cup is red")
    assert engine.interact("cup where what-color?").output == "unknown"


def test_role_cannot_escape_its_operand_slot(engine):
    from dataclasses import replace

    bindings = dict(engine.knowledge.bindings)
    move = bindings["move"]
    bindings["move"] = replace(move, operation=replace(move.operation, operand=0))
    changed = Engine(replace(engine.knowledge, bindings=bindings))
    (reading,) = changed.interpret("cup move to kitchen")
    assert reading.conflicts == {"destination"}
    assert not reading.score
    changed.interact("cup at garden")
    changed.interact("cup move to kitchen")
    assert changed.interact("cup where?").output == "garden"
