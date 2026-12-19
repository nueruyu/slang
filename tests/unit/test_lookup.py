import pytest

from slang.language import LexicalSense, Lexicon
from slang.semantic import (
    Concept,
    SemanticSpace,
    SemanticVector,
    branch_affinity,
    compare_vectors,
)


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
        space = SemanticSpace([root, *features, a, b])
        expected = compare_vectors([a.vector], [b.vector], space.weights)[0].item()
        assert branch_affinity(space, "b", "a", "root") == expected
        assert branch_affinity(space, "a", "b", "root") == expected
