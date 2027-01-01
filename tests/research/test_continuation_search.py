"""Specification-derived probes for the opt-in continuation experiment."""

from collections import Counter
from dataclasses import replace
from itertools import islice

import pytest
from evals.continuation_search import (
    ContinuationEngine,
    ContinuationParser,
    ContinuationSource,
    ExhaustiveEngine,
)
from slang_core.inference import EvaluationBudget
from slang_language import Engine, load_knowledge
from slang_language._text_source import TextSource
from slang_language.language import Lexicon


def formed(parser):
    return (node for node in parser.formations() if node is not None)


def test_pending_modifiers_wait_for_their_operand_before_the_query():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    parser = ContinuationParser(engine, ("red", "light", "cup", "where"))
    first = next(formed(parser))
    assert first.complete
    assert first.source.concept.id == "where"
    subject = first.arguments[0]
    assert subject.source.concept.id == "red_property"
    assert subject.arguments[0].source.concept.id == "light_weight_property"
    assert subject.head.concept.id == "cup"
    assert first.extent == frozenset(range(4))


def test_an_unfinished_relation_does_not_invent_an_operand():
    knowledge = load_knowledge("datasets/spatial-world")
    modifier = next(
        sense
        for sense in knowledge.lexicon.lookup("red")
        if sense.concept_id == "red_property"
    )
    knowledge = replace(
        knowledge,
        lexicon=Lexicon({**knowledge.lexicon.entries, "pending": (modifier,)}),
    )
    engine = Engine(knowledge)
    parser = ContinuationParser(engine, ("pending", "pending"))
    assert list(formed(parser)) == []


def test_later_meanings_remain_available_after_the_first_connection():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    parser = ContinuationParser(engine, ("light", "cup", "where"))
    first = list(
        islice(
            (node for node in formed(parser) if node.source.concept.id == "where"), 2
        )
    )
    assert {node.arguments[0].source.concept.id for node in first} == {
        "light_weight_property",
        "light_brightness_property",
    }


def test_same_shape_meanings_share_the_constructed_relation():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    parser = ContinuationParser(engine, (*(["light"] * 8), "cup", "where"))
    stream = formed(parser)
    first = next(stream)
    visits = parser.visits
    second = next(stream)
    assert first != second
    assert first.shape == second.shape
    assert parser.visits == visits


@pytest.mark.parametrize(
    "text",
    [
        "cup where?",
        "red cup where?",
        "cup is red",
        "cup move to kitchen",
        "light cup where?",
        "red cup is light",
        "cup is not red",
        "unseen move to kitchen",
    ],
)
def test_complete_small_cases_keep_all_meanings_and_raw_weights(text):
    results = []
    for cls in (ExhaustiveEngine, ContinuationEngine):
        engine = cls(load_knowledge("datasets/spatial-world"))
        engine.memory.publish([{("cup", "location"): "kitchen"}])
        task = engine.evaluate(text)
        try:
            result = task.run(EvaluationBudget(total_seconds=3), limit=0)
            assert result.meaning_complete
            results.append(
                Counter(
                    (
                        row.formation,
                        row.operations,
                        row.expression,
                        row.conflicts,
                        row.comparisons,
                        row.expectations,
                        row.log_prior,
                        row.verifying,
                        row.inferred_attributes,
                    )
                    for row in result.readings
                )
            )
        finally:
            task.close()
    assert results[0] == results[1]


def test_first_fitting_chain_reaches_meaning_without_the_exhaustive_chart():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.memory.publish(
        [
            {
                ("cup", "location"): "kitchen",
                ("cup", "weight"): "light_weight",
            }
        ]
    )
    words = (*(["light"] * 8), "cup", "where")
    source = ContinuationSource(TextSource(engine, words, question=True))
    list(source.prepare())
    stream = source.interpretations()
    try:
        first = next(stream)
        assert first.recognition_log_weight == 0
        assert first.log_prior == 0
        assert not first.comparisons
        assert first.operations[0].attribute == "location"
        assert first.operations[0].target.labels == {"cup"}
        assert first.operations[0].target.attributes["weight"] == {"light_weight": 1}
        assert source.baseline.chart.spans == {}
        assert first.formation.extent == frozenset(range(len(words)))
    finally:
        stream.close()
