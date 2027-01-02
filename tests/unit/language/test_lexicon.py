import pytest
from slang_language.models import LexicalSense, Lexicon


def test_reverse_lookup_preserves_priority_and_spelling_ties():
    lexicon = Lexicon(
        {
            "a": (LexicalSense("first", 0.1), LexicalSense("second", 0.9)),
            "c": (LexicalSense("first", 1),),
            "b": (LexicalSense("first", 1),),
        }
    )
    assert lexicon.realize("first") == "b"
    assert lexicon.realize("second") == "a"
    with pytest.raises(ValueError):
        lexicon.realize("missing")
