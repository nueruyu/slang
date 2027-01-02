"""A later observation can change which retained reading leads."""

from math import exp

import pytest
from slang_core.inference import SearchBudget
from slang_core.models.relational import BoundOperation
from slang_language import Engine, load_knowledge
from slang_language.implementations.parsing._prefix_search import PrefixSearch


@pytest.mark.parametrize("mode", ["incremental", "ordinary"])
def test_later_input_selects_the_retained_noun_without_reordering_lexicon(
    mode, monkeypatch
):
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.interact("dog is not not at red", budget=SearchBudget(max_steps=1000))
    assert engine.knowledge.lexicon.lookup("blue")[0].concept_id == "blue_property"
    expected = BoundOperation("input", "blue", "location", "kitchen")
    observed = []
    original = PrefixSearch.step

    def capture(search):
        result = original(search)
        if result is not None:
            observed.append(
                (
                    search.words,
                    search.meanings.inspect(result),
                    tuple(
                        (node, search.meanings.priority(node))
                        for node in search.order.retained
                    ),
                )
            )
        return result

    monkeypatch.setattr(PrefixSearch, "step", capture)
    text = "blue is not not at kitchen"
    if mode == "incremental":
        understanding = engine.begin()
        understanding.feed(text)
    else:
        task = engine.evaluate(text)
        task.run(SearchBudget(max_steps=1000), limit=0)
        task.close()
    first = next(rows for words, rows, _ in observed if words == ("blue",))
    assert first[0].formation.source.concept.id == "blue_property"
    assert exp(first[0].log_weight) == 1
    final, offered = next(
        (rows, offered)
        for words, rows, offered in observed
        if words == tuple(text.split())
    )
    # The highest offered weight leads, even when another valid interpretation
    # outranks the originally studied noun. Never add a noun/completion bonus.
    assert max(row.log_weight for row in final) == max(weight for _, weight in offered)
    noun = [
        (node, weight)
        for node, weight in offered
        if node.complete and node.head.concept.id == "blue"
    ]
    assert noun
    assert max(exp(weight) for _, weight in noun) == pytest.approx(0.94712)
    if mode == "incremental":
        # Allow the offered readings with at least the noun weight to run first.
        # This bound follows the competing weights, not a lexical preference.
        noun_weight = max(weight for _, weight in noun)
        preceding = sum(weight >= noun_weight for _, weight in offered)
        understanding.advance(max_steps=preceding)
        assert any(
            expected in row.operations and not row.pending
            for row in understanding.snapshot()
        )
