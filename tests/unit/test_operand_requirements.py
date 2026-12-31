from math import exp, fsum

import pytest
from slang_core.inference import (
    Interpretation,
    OperandRequirement,
    weigh_interpretations,
)
from slang_core.semantic import Concept, SemanticSpace


@pytest.fixture
def space():
    return SemanticSpace(
        [
            Concept("color"),
            Concept("red"),
            Concept("blue"),
            Concept("physical", attributes={"color": frozenset()}),
            Concept("cup", {"physical"}),
            Concept("red_cup", {"physical"}, attributes={"color": {"red"}}),
            Concept("blue_cup", {"physical"}, attributes={"color": {"blue"}}),
            Concept("unknown"),
        ]
    )


def requirement(term, *, novel=False):
    return OperandRequirement("apply-color", (0, 2), term, frozenset({"color"}), novel)


@pytest.mark.parametrize("term", ["cup", "red_cup", "blue_cup"])
def test_ownership_includes_empty_and_inherited_fields(space, term):
    assert requirement(term).fitness(space) == 1
    assert requirement("unknown").fitness(space) == 0


def reading(term, *, novel=False):
    return Interpretation(
        None, (), frozenset(), requirements=(requirement(term, novel=novel),)
    )


@pytest.mark.parametrize("known", [("cup",), ("cup", "red_cup", "blue_cup")])
def test_new_concept_mass_does_not_depend_on_existing_count(space, known):
    rows = weigh_interpretations(
        [*(reading(term) for term in known), reading("unknown", novel=True)], space
    )
    new = [r for r in rows if r.requirements[0].novel]
    assert fsum(exp(r.log_prior) for r in rows) == pytest.approx(1)
    assert exp(new[0].log_prior) == pytest.approx(1 / 21)


def test_unknown_whole_concept_and_inferred_attribute_both_survive(space):
    rows = weigh_interpretations(
        [reading("red"), reading("unknown", novel=True)], space
    )
    assert len(rows) == 3
    existing = [r for r in rows if not r.inferred_attributes]
    inferred = [r for r in rows if r.inferred_attributes]
    assert exp(existing[0].log_prior) == pytest.approx(1 / 21)
    assert sorted(exp(r.log_prior) for r in inferred) == pytest.approx([10 / 21] * 2)
    assert not space.concepts["red"].attributes


def test_shared_requirement_is_not_multiplied_twice(space):
    r = reading("cup")
    repeated = Interpretation(None, (), frozenset(), requirements=r.requirements * 2)
    assert (
        weigh_interpretations([r], space)[0].log_prior
        == weigh_interpretations([repeated], space)[0].log_prior
    )
