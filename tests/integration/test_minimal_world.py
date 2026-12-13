from dataclasses import replace

from slang import Engine, Knowledge
from slang.language import LexicalSense, Lexicon
from slang.semantics import Concept


def test_unknown_and_successive_location_updates(knowledge: Knowledge) -> None:
    engine = Engine(knowledge)

    assert engine.interact("ball where?").output == "unknown"
    assert engine.interact("ball at a").output is None
    assert engine.interact("ball where?").output == "ball at a"
    assert engine.interact("ball move to a").output is None
    assert engine.interact("ball move from a to b").output is None
    assert engine.interact("ball where?").output == "ball at b"
    assert engine.interact("ball move from b to a").output is None
    assert engine.interact("ball where?").output == "ball at a"
    assert len(engine.memory.observations) == 4


def test_generation_preserves_meaning(knowledge: Knowledge) -> None:
    engine = Engine(knowledge)
    engine.interact("ball at b")

    turn = engine.interact("ball where?")

    assert turn.evaluation is not None and turn.evaluation.output is not None
    assert turn.output is not None
    parsed = engine.interpret(turn.output).selected
    assert parsed is not None
    assert parsed.expression == turn.evaluation.output


def test_new_entities_need_only_model_data(knowledge: Knowledge) -> None:
    knowledge = replace(
        knowledge,
        concepts={
            **knowledge.concepts,
            "box": Concept("box", knowledge.concepts["ball"].vector),
            "c": Concept("c", knowledge.concepts["a"].vector),
        },
        lexicon=Lexicon({
            **knowledge.lexicon.entries,
            "box": (LexicalSense("box", 1.0),),
            "c": (LexicalSense("c", 1.0),),
        }),
    )
    engine = Engine(knowledge)
    engine.interact("ball move to a")
    engine.interact("box move to c")

    assert engine.interact("ball where?").output == "ball at a"
    assert engine.interact("box where?").output == "box at c"


def test_unrecognized_input_does_not_mutate_memory(knowledge: Knowledge) -> None:
    engine = Engine(knowledge)
    engine.interact("ball at a")

    result = engine.interact("ball move fron a to b")

    assert result.output == "unknown"
    assert result.inference.unrecognized_words == ("fron",)
    assert engine.interact("ball where?").output == "ball at a"


def test_coordinate_edit_changes_interpretation(knowledge: Knowledge) -> None:
    engine = Engine(knowledge)
    assert engine.interpret("ball move to a").selected is not None
    edited = replace(
        knowledge,
        concepts={
            **knowledge.concepts,
            "a": Concept("a", knowledge.concepts["ball"].vector),
        },
    )

    assert Engine(edited).interpret("ball move to a").selected is None
