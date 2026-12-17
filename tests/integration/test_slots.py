from dataclasses import replace
from pathlib import Path

import pytest

from slang import Engine, load_knowledge
from slang.inference.slots import slot_bindings
from slang.semantic import SemanticVector
from slang.temporal import TemporalElement, TemporalLink, TemporalSequence


@pytest.fixture(scope="module")
def world():
    return load_knowledge(
        Path(__file__).resolve().parents[2] / "datasets/spatial-world"
    )


@pytest.fixture(scope="module")
def with_modifier(world):
    modifier = TemporalSequence(
        "modifier-before-nominal",
        0,
        tuple(
            TemporalElement(SemanticVector({axis: 1}))
            for axis in ("adjectival", "nominal")
        ),
        (TemporalLink(1),),
    )
    return replace(world, temporal_patterns=(*world.temporal_patterns, modifier))


def _bindings(world, text):
    prediction = Engine(world).interact(text).predictions[0]
    return slot_bindings(world, prediction)


def _effects(world, binding):
    return list(
        binding.contributions(world.space, exclude_roots=frozenset({"grammar"}))
    )


def test_same_axis_keeps_distinct_values_on_an_unmodified_noun(with_modifier):
    cup = with_modifier.concepts["cup"]
    assert cup.slot_count == 0
    for color in ("red", "blue"):
        (binding,) = _bindings(with_modifier, f"{color} cup")
        (effect,) = _effects(with_modifier, binding)
        assert effect.axis == "color_value"
        assert effect.source.concept.id == color
        assert effect.targets[0].concept == cup
        assert effect.weight == 1
    assert "color_value" not in cup.vector.coordinates


@pytest.mark.parametrize(("word", "weight"), [("at", 1), ("in", 0.5)])
def test_overlapping_paths_contribute_once_per_ordered_pair(world, word, weight):
    (binding,) = _bindings(world, f"cup {word} kitchen")
    (effect,) = _effects(world, binding)
    assert [x.concept.id for x in effect.targets] == ["cup", "kitchen"]
    assert (effect.axis, effect.weight) == ("current_location", weight)


def test_missing_endpoint_is_unresolved(world):
    (binding,) = _bindings(world, "at kitchen")
    assert [x.concept.id for x in binding.candidates] == ["kitchen"]
    assert not _effects(world, binding)


def test_surplus_matches_leave_only_the_ambiguous_source_unresolved(with_modifier):
    modifier, relation = _bindings(with_modifier, "red cup at kitchen")
    assert [x.concept.id for x in modifier.candidates] == ["cup", "kitchen"]
    assert not _effects(with_modifier, modifier)
    assert _effects(with_modifier, relation)[0].axis == "current_location"


def test_competing_relations_do_not_silently_overwrite_each_other(world):
    bindings = _bindings(world, "fish belongs in pond")
    effects = [e for b in bindings for e in _effects(world, b)]
    assert {e.axis for e in effects} == {"home_relation", "current_location"}
    assert all([t.concept.id for t in e.targets] == ["fish", "pond"] for e in effects)


@pytest.mark.parametrize(
    ("phrase", "first", "second", "place"),
    [
        ("from garden to kitchen", "from", "to", "kitchen"),
        ("to kitchen from garden", "to", "from", "garden"),
    ],
)
def test_motion_preserves_the_unresolved_branch_in_both_orders(
    world, phrase, first, second, place
):
    motion, earlier, later = _bindings(world, f"cup move {phrase}")
    assert [x.concept.id for x in motion.targets] == ["cup", first, second]
    assert earlier.targets is None
    assert [x.concept.id for x in later.targets] == ["move", place]
