import pytest
from slang_core.semantic import (
    AdaptiveComparison,
    Concept,
    SemanticSpace,
    SemanticVector,
    branch_affinity,
    compare_vectors,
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


@pytest.mark.parametrize("size", [1, 3, 6, 7, 12])
def test_branch_kernel_matches_matrix_with_shared_ancestors(size):
    root = Concept("root", SemanticVector({}))
    features = [Concept(str(i), SemanticVector({"root": 1})) for i in range(size)]
    for strength in (0.1, 0.7):
        a = Concept(
            "a", SemanticVector({"root": 1, **{c.id: strength for c in features}})
        )
        b = Concept(
            "b", SemanticVector({"root": 1, **{c.id: 0.4 for c in features[::2]}})
        )
        space = SemanticSpace([root, *features, a, b], comparison=AdaptiveComparison())
        simple = SemanticSpace([root, *features, a, b])
        expected = compare_vectors([a.vector], [b.vector], space.weights)[0].item()
        assert branch_affinity(simple, "a", "b", "root") == pytest.approx(
            expected, abs=1e-14
        )
        assert branch_affinity(space, "b", "a", "root") == expected
        assert branch_affinity(space, "a", "b", "root") == expected


def test_axis_presence_stops_early_but_scoring_resumes_at_the_next_depth(monkeypatch):
    from slang_core.semantic import membership_levels

    root = Concept("root", SemanticVector({}))
    mid = Concept("mid", SemanticVector({"root": 1}))
    leaf = Concept("leaf", SemanticVector({"mid": 0.7, "root": 0.2}))
    space = SemanticSpace([root, mid, leaf])
    expected = space.abstraction_levels(leaf.vector)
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
