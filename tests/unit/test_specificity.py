import pytest
from slang_core.semantic import (
    Concept,
    LocalSemanticSpace,
    SemanticFit,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    match_rows,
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


def test_shared_descendants_only_remove_matching_ancestors_per_pair() -> None:
    space = SemanticSpace(
        [
            _axis("root"),
            _axis("middle", root=1),
            _axis("child", middle=1),
            _axis("other", root=1),
        ]
    )
    weights = space.axis_weights(
        {"root": 0.2, "middle": 0.4, "child": 0.8, "other": 0.6}
    )
    full = SemanticVector({"root": 1, "child": 1})
    parent = SemanticVector({"root": 1})
    conflict = SemanticVector({"root": 0, "child": 1})
    rows = [full, parent, conflict, SemanticVector({"root": 1, "other": 1})]
    fits = [SemanticFit.compare(row, full, weights) for row in rows]
    assert [fit.score for fit in fits] == pytest.approx([1, 0.5, 0.8, 0.5])

    # A second descendant can imply the same ancestor. Missing properties
    # still count in the denominator after removing the redundant request.
    expected = SemanticVector({"root": 1, "other": 1, "child": 1})
    local = LocalSemanticSpace.from_vectors(rows)
    batch = match_rows(local.encode(rows), local, expected, weights)
    scalar = [SemanticFit.compare(row, expected, weights).score for row in rows]
    assert scalar[0] == 0.5
    assert batch == pytest.approx(scalar)
