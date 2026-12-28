import pytest
from slang_core.semantic import (
    Concept,
    SemanticSpace,
    SemanticVector,
)
from slang_language.language import LexicalSense, Lexicon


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


def test_axis_presence_stops_early_but_scoring_resumes_at_the_next_depth(monkeypatch):
    from slang_core.semantic import membership_levels

    root = Concept("root", SemanticVector({}))
    mid = Concept("mid", SemanticVector({"root": 1}))
    leaf = Concept("leaf", SemanticVector({"mid": 0.7, "root": 0.2}))
    space = SemanticSpace([root, mid, leaf])
    expected = space.abstraction_levels(leaf.parent_links)
    calls = []
    project = space._project_once

    def counted(vector, *, retain_terminal):
        calls.append(vector)
        return project(vector, retain_terminal=retain_terminal)

    monkeypatch.setattr(space, "_project_once", counted)
    assert space.has_axis("leaf", "root")
    assert not calls
    assert membership_levels(space, "leaf", "root") == ((0, 0.2), (1, 0.7))
    assert space.concept_levels("leaf") == expected
    assert not space.has_axis("leaf", "missing")
    assert calls == list(expected)
