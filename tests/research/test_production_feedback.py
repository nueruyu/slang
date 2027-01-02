"""The ordinary API uses semantic feedback, not a separate experiment engine."""

from dataclasses import replace
from itertools import zip_longest
from math import exp

import pytest
from slang_core.inference import EvaluationBudget
from slang_language import Engine, TextSource, load_knowledge
from slang_language.language import Lexicon


def test_worlds_can_interleave_preparation_without_repeating_input():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    words = ("white", "mouse", "where")
    source = TextSource(engine, words, question=True)
    for _ in zip_longest(source.prepare_input(), source.prepare_input()):
        pass
    assert source.words == list(words)
    assert all(node.extent == frozenset(range(3)) for node in source.chart.formations)


def test_incremental_feed_does_not_request_the_complete_chart():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    stream = engine.begin()
    forms = stream.feed("red cup")
    assert stream.words == ("red", "cup")
    assert forms
    assert stream._source.baseline.words == []


def engine_with_light_cup(attribute, reverse=False):
    knowledge = load_knowledge("datasets/spatial-world")
    if reverse:
        knowledge = replace(
            knowledge,
            lexicon=Lexicon(
                {k: tuple(reversed(v)) for k, v in knowledge.lexicon.entries.items()}
            ),
        )
    engine = Engine(knowledge)
    value = "light_weight" if attribute == "weight" else "light_brightness"
    engine.memory.publish([{("cup", "location"): "kitchen", ("cup", attribute): value}])
    return engine


@pytest.mark.parametrize("attribute", ["weight", "brightness"])
@pytest.mark.parametrize("reverse", [False, True])
def test_normal_incremental_input_uses_memory_before_the_question(attribute, reverse):
    engine = engine_with_light_cup(attribute, reverse)
    before = tuple(engine.memory.parents())
    stream = engine.begin()
    stream.add("light")
    stream.add("cup")
    stream.advance(max_steps=8)
    matches = [
        r for r in stream.snapshot() if r.subject == "cup" and r.term is not None
    ]
    strongest = max(matches, key=lambda r: r.log_weight)
    assert attribute in strongest.term.attributes
    assert exp(strongest.selection_log_weight) == pytest.approx(0.95)
    assert tuple(engine.memory.parents()) == before


@pytest.mark.parametrize("attribute", ["weight", "brightness"])
def test_normal_bounded_input_preserves_all_eight_modifiers(attribute):
    engine = engine_with_light_cup(attribute)
    task = engine.evaluate(" ".join(["light"] * 8 + ["cup", "where?"]))
    expected_modifier = (
        "light_weight_property"
        if attribute == "weight"
        else "light_brightness_property"
    )

    def occurrences(node):
        found = {node.source.key: node.source.concept.id}
        for child in node.arguments:
            if child is not None:
                found.update(occurrences(child))
        return found

    try:
        result = task.run(EvaluationBudget(max_steps=1000))
        assert result.answers and result.answers[0].value == "kitchen"
        assert any(
            r.viable
            and all(
                occurrences(r.formation).get(i) == expected_modifier for i in range(8)
            )
            and any(
                op.kind == "read"
                and getattr(op.target, "labels", ()) == {"cup"}
                and attribute in op.target.attributes
                for op in r.operations
            )
            and r.formation.extent == frozenset(range(10))
            for r in result.readings
        )
    finally:
        task.close()
