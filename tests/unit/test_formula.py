import pytest
from slang_core.knowledge import attach_effect
from slang_core.relational import Shape, Slot
from slang_core.semantic import (
    Composition,
    Concept,
    Meaning,
    SemanticSpace,
    SemanticVector,
    intersection,
)


def test_overlap_preserves_specific_and_abstract_axes_without_changing_inputs():
    space = SemanticSpace(
        [
            Concept("cup", {"container"}),
            Concept("container"),
            Concept("red", {"color"}),
            Concept("blue", {"color"}),
            Concept("color"),
        ]
    )
    a = SemanticVector({"cup": 0.5, "red": 1})
    b = SemanticVector({"cup": 1, "blue": 1})
    result = intersection(space, a, b)
    assert result.coordinates == {
        "cup": 0.5,
        "container": 0.5,
        "color": 1,
    }
    assert result == intersection(space, b, a)
    assert a.coordinates == {"cup": 0.5, "red": 1}
    assert not intersection(space, a, SemanticVector({})).coordinates


def test_shared_ancestor_at_different_depths_is_counted_once():
    space = SemanticSpace(
        [Concept("leaf", {"root", "mid"}), Concept("mid", {"root"}), Concept("root")]
    )
    result = intersection(
        space, space.project_concept("leaf"), space.project_concept("root")
    )
    assert result.coordinates == {"root": 1}


@pytest.mark.parametrize(
    "raw",
    [["and", "a", "missing"], ["unknown", "a", "a"], ["add", "a"], ["and", "a", "b"]],
)
def test_formulas_require_known_operations_and_required_inputs(raw):
    shape = Shape(
        "pair",
        declared_slots=(
            Slot("x", "value", name="a"),
            Slot("y", "value", name="b", optional=True),
        ),
    )
    with pytest.raises(ValueError):
        attach_effect(shape, {"slots": {"a": {}, "b": {}}, "formula": raw}, set())


def test_parent_attributes_are_inherited_edited_and_compared_by_axis():
    space = SemanticSpace(
        [
            Concept("item", {"parent"}),
            Concept("parent", {"base"}),
            Concept("base", attributes={"finish": {"metal"}}),
            Concept("finish"),
            Concept("metal"),
            Concept("matte"),
        ]
    )
    item = Composition({"item"})
    base = Meaning.from_term(space, item)
    assert base.at(0).coordinates == {"item": 1}
    assert base.at(1).coordinates == {"parent": 1}
    assert base.at(0, "attribute", "finish").coordinates == {"metal": 1}
    changed = item.modified("finish", "metal", "remove").modified("finish", "matte")
    updated = Meaning.from_term(space, changed)
    assert updated.at(0, "attribute", "finish").coordinates == {"matte": 1, "metal": -1}
    assert base == Meaning.from_term(space, item)


def test_specificity_changes_only_comparison_even_for_zero_weight():
    from slang_core.scoring import meaning_affinity

    def compare(weight):
        space = SemanticSpace(
            [Concept("shared", specificity=weight), Concept("other", specificity=1)]
        )
        a = Meaning.from_term(space, Composition({"shared", "other"}))
        b = Meaning.from_term(space, "shared")
        common = a.combine(b, "and")
        assert common == b == common.combine(b, "and")
        assert a.combine(common, "subtract").at(0).coordinates == {"other": 1}
        return common, meaning_affinity(space, a, b)

    low, low_score = compare(0)
    high, high_score = compare(1)
    assert low == high
    assert low_score == 0 < high_score == pytest.approx(2 / 3)


def test_alignment_uses_shared_ancestor_regardless_of_hop_count():
    from slang_core.scoring import Comparison, meaning_affinity
    from slang_core.semantic import TurnProjections

    space = SemanticSpace([Concept("cup", {"container"}), Concept("container")])
    cup, container = (Meaning.from_term(space, key) for key in ("cup", "container"))
    for a, b in ((cup, container), (container, cup)):
        assert a.combine(b, "and") == container
        assert 0 < meaning_affinity(space, a, b) < 1
    assert cup.combine(container, "subtract").levels == (cup.levels[0],)
    (score,) = Comparison.connection(TurnProjections(space), "cup", "container")
    assert score.affinity == meaning_affinity(space, cup, container)


def test_negative_values_are_scoped_and_agreement_is_directional():
    from slang_core.scoring import meaning_affinity, meaning_relatedness

    space = SemanticSpace(
        [Concept("cup"), Concept("color"), Concept("red", {"color"}), Concept("heavy")]
    )
    value = Meaning.from_term(space, Composition({"cup"}).modified("color", "red"))
    negative = value.negate("attribute", "color")
    assert negative.at(0).coordinates == {"cup": 1}
    assert negative.at(1, "attribute", "color").coordinates == {"color": 1}
    assert negative.at(0, "attribute", "color").coordinates == {"red": -1}
    assert negative.negate("attribute", "color") == value
    a = Meaning.from_term(space, "red")
    assert meaning_relatedness(space, a, a.negate()) == 1
    assert meaning_affinity(space, a, a.negate()) == -1
    assert meaning_relatedness(space, a, Meaning.from_term(space, "heavy")) == 0
    assert a.combine(a.negate(), "and").at(0).coordinates == {}
    b = Meaning.project(space, {(): SemanticVector({"red": -0.5})})
    assert b.combine(a.negate(), "and").at(0).coordinates == {"red": -0.5}
