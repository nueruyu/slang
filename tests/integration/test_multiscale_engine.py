from dataclasses import replace

from slang import Engine, Knowledge
from slang.inference import LodSearchPolicy, MultiscaleSearchPolicy
from slang.language import LexicalSense, Lexicon
from slang.semantics import Concept


def test_multiscale_interaction_records_observation_vectors(knowledge: Knowledge) -> None:
    engine = Engine(knowledge, multiscale=MultiscaleSearchPolicy())

    assert engine.interact("ball where?").output == "unknown"
    movement = engine.interact("ball move to a")
    assert movement.inference.selected is not None
    assert movement.inference.selected.vector is not None
    entries = engine.memory.background.related(("physical_object",), 16)
    assert len(entries) == 1
    assert entries[0].vector == movement.inference.selected.vector

    next_turn = engine.interact("ball move from a to b")
    assert next_turn.inference.selected is not None
    assert any(
        entries[0].id in level.background_ids
        for level in next_turn.inference.multiscale_levels
    )
    assert engine.interact("ball where?").output == "ball at b"


def test_multiscale_retains_distinct_tied_meanings(knowledge: Knowledge) -> None:
    alternate = Concept("alternate", knowledge.concepts["a"].vector)
    knowledge = replace(
        knowledge,
        concepts={**knowledge.concepts, alternate.id: alternate},
        lexicon=Lexicon({
            **knowledge.lexicon.entries,
            "a": (LexicalSense("a", 0.5), LexicalSense(alternate.id, 0.5)),
        }),
    )
    engine = Engine(
        knowledge,
        multiscale=MultiscaleSearchPolicy(
            LodSearchPolicy(levels=2, bins=4, beam_width=8)
        ),
    )
    turn = engine.interact("ball move to a")

    assert turn.inference.selected is None
    assert turn.output == "unknown"
    assert not engine.memory.facts
