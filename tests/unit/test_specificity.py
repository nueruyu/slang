import pytest
from slang_core.semantic import (
    Concept,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    match_terms,
)


def _axis(name: str, **parents: float) -> Concept:
    return Concept(
        name, SemanticVector(parents), scales={k: 0.25 for k, v in parents.items() if v}
    )


def test_zero_and_missing_axes_do_not_change_a_concept_match():
    terms = TurnProjections(
        SemanticSpace(
            [
                _axis("root"),
                _axis("a", root=1),
                _axis("b", root=1),
                _axis("query", a=1, b=1),
                _axis("missing", a=1),
                _axis("zero", a=1, b=0),
            ]
        )
    )
    assert match_terms(terms, "query", "missing") == match_terms(terms, "query", "zero")


def test_unrelated_growth_cannot_change_path_scales():
    original = [
        Concept("domain"),
        Concept("root", {"domain"}, scales={"domain": 0.2}),
        Concept("leaf", {"root"}, scales={"root": 0.2}),
    ]
    for extra in ([], [Concept("other", {"root"}), Concept("unrelated")]):
        terms = TurnProjections(SemanticSpace(original + extra))
        assert match_terms(terms, "root", "leaf").specificity == pytest.approx(0.5)


def test_implicit_identity_distinguishes_siblings_without_changing_projection() -> None:
    space = SemanticSpace(
        [
            _axis("parent"),
            _axis("a", parent=1),
            _axis("b", parent=1),
        ]
    )
    terms = TurnProjections(space)
    assert match_terms(terms, "a", "a").score == 1
    assert match_terms(terms, "a", "b").contribution == 0
    assert match_terms(terms, "a", "a").contribution == 1
    assert space.project_concept("a", 1).coordinates == {"parent": 1}
