from pathlib import Path

from slang import Engine, load_knowledge
from slang.inference import InferencePolicy

_ROOT = Path(__file__).resolve().parents[2]


def test_minimal_observation_generates_a_continuation() -> None:
    engine = Engine(load_knowledge(_ROOT / "examples/minimal-world/knowledge.json"))

    result = engine.interact("ball where?")

    assert result.output == "unknown"
    assert result.termination == "end"
    assert tuple(item.selected.concept_id for item in result.predictions if item.selected) == (
        "unknown", "@end"
    )


def test_memory_is_used_as_ordered_context() -> None:
    engine = Engine(load_knowledge(_ROOT / "examples/minimal-world/knowledge.json"))
    movement = engine.interact("ball move to a")
    assert movement.output is None
    answer = engine.interact("ball where?")
    assert answer.output == "ball at a"
    assert answer.termination == "end"


def test_unrecognized_input_keeps_its_position() -> None:
    engine = Engine(load_knowledge(_ROOT / "datasets/spatial-world"))
    result = engine.interact("unrecognized ball")

    assert result.output == "unknown"
    assert result.termination == "unknown_input"
    assert result.unrecognized_words == ("unrecognized",)
    assert () in engine.memory.context(32)


def test_structured_dataset_generates_without_composition_schemas() -> None:
    knowledge = load_knowledge(_ROOT / "datasets/spatial-world")
    engine = Engine(knowledge, policy=InferencePolicy(retrieval_limit=32))
    result = engine.interact("notebook at office")
    assert result.predictions
    assert result.predictions[0].levels
    assert result.termination in {"end", "abstained", "limit"}
    assert not hasattr(knowledge, "compositions")
