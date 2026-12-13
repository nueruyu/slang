from dataclasses import replace

from slang import Engine, Knowledge
from slang.language import LexicalSense, Lexicon
from slang.semantics import Concept, SemanticVector


def test_composition_can_override_lexical_prior(knowledge: Knowledge) -> None:
    distractor = Concept(
        "a_object",
        SemanticVector({"nominal": 1.0, "physical_object": 1.0, "location": 0.3}),
    )
    knowledge = replace(
        knowledge,
        concepts={**knowledge.concepts, distractor.id: distractor},
        lexicon=Lexicon({
            **knowledge.lexicon.entries,
            "a": (LexicalSense(distractor.id, 0.6), LexicalSense("a", 0.4)),
        }),
    )

    result = Engine(knowledge).interpret("ball move to a")

    assert result.selected is not None
    assert result.selected.expression.arguments["location"] == "a"
    assert len(result.candidates) == 2
    assert all(candidate.score.compatible for candidate in result.candidates)
    assert result.candidates[1].score.lexical_log_prior > result.selected.score.lexical_log_prior
    assert result.candidates[1].score.semantic_penalty > result.selected.score.semantic_penalty
    assert result.selected.score.slots[-1].abstraction_errors


def test_tied_distinct_meanings_are_not_committed(knowledge: Knowledge) -> None:
    alternate = Concept("alternate", knowledge.concepts["a"].vector)
    knowledge = replace(
        knowledge,
        concepts={**knowledge.concepts, alternate.id: alternate},
        lexicon=Lexicon({
            **knowledge.lexicon.entries,
            "a": (LexicalSense("a", 0.5), LexicalSense(alternate.id, 0.5)),
        }),
    )
    engine = Engine(knowledge)

    result = engine.interact("ball move to a")

    assert result.inference.selected is None
    assert len(result.inference.candidates) == 2
    assert result.output == "unknown"
    assert not engine.memory.facts


def test_reversed_origin_and_destination_are_distinct(knowledge: Knowledge) -> None:
    engine = Engine(knowledge)
    forward = engine.interpret("ball move from a to b").selected
    backward = engine.interpret("ball move from b to a").selected

    assert forward is not None and backward is not None
    assert forward.expression.arguments == {"entity": "ball", "origin": "a", "location": "b"}
    assert backward.expression.arguments == {"entity": "ball", "origin": "b", "location": "a"}


def test_wrong_role_order_is_rejected(knowledge: Knowledge) -> None:
    result = Engine(knowledge).interpret("ball move to a from b")

    assert result.selected is None
    assert len(result.candidates) == 1
    assert not result.candidates[0].score.compatible
