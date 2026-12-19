import pytest

from slang import Engine, load_knowledge
from slang.semantic import Exclusion, Property


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


def test_standalone_and_bound_negation_are_pure_expressions(engine):
    negative = Exclusion("negated_value", "red")
    result = engine.interact("not not red")
    assert result.execution.readings[0].expression == Property(
        "color_value", Exclusion("negated_value", negative)
    )
    assert not result.execution.committed
    assert not engine.interact("not red cup").execution.committed
    assert engine.interact("cup what-color?").output == "unknown"
    engine.interact("not red cup at kitchen")
    assert engine.interact("not red cup where?").output == "kitchen"
    assert engine.memory.state(engine.knowledge).heap.read("cup", "color_value") is None


def test_sibling_constraints_and_nested_values_are_distinct(engine):
    heap = engine.memory.state(engine.knowledge).heap
    engine.interact("cup at kitchen")
    for value in ("red", "blue"):
        engine.interact(f"cup is not {value}")
    address = heap.read("cup", "color_value")
    assert heap.exclusions(address) == {
        ("negated_value", "red"),
        ("negated_value", "blue"),
    }
    assert not engine.interact("cup is not blue").execution.committed
    assert engine.interact("not red cup where?").output == "kitchen"
    assert engine.interact("not not red cup where?").output == "unknown"
    assert engine.interact("cup what-color?").output == "unknown"
    engine.interact("cup is white")
    with pytest.raises(KeyError):
        heap.meaning(address)


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_no_implicit_simplification_and_transitive_collection(engine, depth):
    heap = engine.memory.state(engine.knowledge).heap
    result = engine.interact("cup is " + "not " * depth + "red")
    assert result.execution.committed
    address = heap.read("cup", "color_value")
    chain = []
    for _ in range(depth):
        chain.append(address)
        address = heap.read(address, "negated_value")
    assert address == "red"
    assert engine.interact("cup what-color?").output == "unknown"
    engine.interact("cup is blue")
    for address in chain:
        with pytest.raises(KeyError):
            heap.meaning(address)
