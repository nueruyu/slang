import pytest

from slang import Engine, load_knowledge
from slang.semantic import Composition


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def test_expression_alone_does_not_write_or_retain_a_subject(engine):
    engine.interact("cup is blue")
    heap = engine.memory.state(engine.knowledge).heap
    result = engine.interact("red cup")
    assert not result.execution.committed
    assert result.execution.readings[0].expression == Composition("cup").modified(
        "color_value", "red"
    )
    assert engine.interact("red cup where?").output == "unknown"
    assert heap.instances("cup") == ()
    assert engine.interact("cup what-color?").output == "blue"


def test_identity_survives_changes_to_the_defining_attribute(engine):
    engine.interact("red cup at kitchen")
    heap = engine.memory.state(engine.knowledge).heap
    (subject,) = heap.instances("cup")
    engine.interact("red cup is blue")
    assert heap.origin(subject).properties == (("color_value", "red"),)
    assert heap.read(subject, "color_value") == "blue"
    assert engine.interact("red cup where?").output == "kitchen"
    engine.interact("red cup at garden")
    assert engine.interact("red cup what-color?").output == "blue"
    assert engine.interact("red cup where?").output == "garden"
    assert heap.instances("cup") == (subject,)
    assert not heap.has_facts("cup")


def test_two_identical_current_colors_do_not_merge_distinct_constructions(engine):
    engine.interact("red cup at kitchen")
    engine.interact("blue cup at garden")
    engine.interact("red cup is blue")
    assert engine.interact("cup where?").output == "unknown"
    assert engine.interact("cup at school").termination == "abstained"
    assert engine.interact("red cup where?").output == "kitchen"
    assert engine.interact("blue cup where?").output == "garden"
    assert engine.interact("cup what-color?").output == "blue"


def test_evaluating_a_question_cannot_allocate_a_missing_compound(engine):
    engine.interact("red cup at kitchen")
    heap = engine.memory.state(engine.knowledge).heap
    before = heap.instances("cup")
    assert engine.interact("blue cup where?").output == "unknown"
    assert engine.interact("blue cup at garden?").output == "unknown"
    assert heap.instances("cup") == before


def test_modifiers_are_preserved_through_transfer_and_implicit_roles(engine):
    engine.interact("dog moves red cup to garden")
    engine.interact("blue cup moved to kitchen")
    assert engine.interact("red cup where?").output == "garden"
    assert engine.interact("blue cup where?").output == "kitchen"


def test_existing_bare_facts_and_a_compound_do_not_authorize_guessing(engine):
    engine.interact("cup at kitchen")
    engine.interact("red cup at garden")
    assert engine.interact("cup at school").termination == "abstained"
    assert engine.interact("red cup where?").output == "garden"
    assert (
        engine.memory.state(engine.knowledge).heap.read("cup", "location") == "kitchen"
    )
