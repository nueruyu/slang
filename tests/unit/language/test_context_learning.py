import pytest
from evals.context import summarize
from slang_core.models.semantic import Concept, SemanticSpace, SemanticVector
from slang_language.implementations.learning import (
    ContextStatistics,
    Example,
    split_examples,
)
from slang_language.models import LexicalSense, Lexicon


def test_shared_sentence_stays_in_one_split_and_unknown_is_not_a_label():
    lexicon = Lexicon(
        {
            "bank": (LexicalSense("shore", 0.5), LexicalSense("lender", 0.5)),
            "river": (LexicalSense("water", 1),),
        }
    )
    train, test, counts = split_examples(
        {
            "shore": ["river bank", "bank bank", "unknown"],
            "lender": [{"text": "river bank."}],
        },
        lexicon,
    )
    assert sorted(item.target for item in train + test) == ["lender", "shore"]
    assert not (train and test)
    assert counts["missing_target"] == counts["ambiguous_position"] == 1
    assert counts["recognized_tokens"] == 6
    assert counts["tokens"] == 7


def test_independent_sources_and_document_frequency():
    space = SemanticSpace(
        [
            Concept("shore", SemanticVector({}), "river"),
            Concept("stream", SemanticVector({"water": 1})),
            Concept("water", SemanticVector({})),
            Concept("lender", SemanticVector({})),
        ]
    )
    lexicon = Lexicon(
        {"river": (LexicalSense("stream", 1),), "lake": (LexicalSense("water", 1),)}
    )
    stats = ContextStatistics(
        space,
        lexicon,
        {"shore": {"also": ["water"]}},
        [
            Example(("the", "river", "river", "bank"), 3, "shore"),
            Example(("the", "bank"), 1, "lender"),
        ],
    )
    assert stats.frequency["river"] == 1
    assert stats.axis_frequency[1]["water"] == 1
    assert stats.evidence("shore", "the", 0)["examples"] == 0
    assert stats.evidence("shore", "river", 0)["examples"] > 0
    assert stats.evidence("lender", "river", 0)["examples"] == 0
    assert stats.evidence("shore", "lake", 0)["semantic"] == 0
    assert stats.evidence("shore", "lake", 1)["semantic"] > 0
    assert stats.evidence("shore", "lake", 0)["relations"] > 0
    assert stats.frequency["lake"] == 0


def test_ties_do_not_inflate_top_choice_accuracy():
    result = summarize(
        [("a", {"a": 0, "b": 0}), ("b", {"a": 0, "b": 1}), ("a", {"a": 0, "b": 1})]
    )
    assert result["unique"] == 2
    assert result["correct"] == 1
    assert result["tie_adjusted_accuracy"] == pytest.approx(0.5)
