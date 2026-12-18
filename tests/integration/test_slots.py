from dataclasses import replace
from pathlib import Path

import pytest

from slang import Engine, load_knowledge
from slang.inference.slots import slot_interpretations
from slang.semantic import Concept, SemanticVector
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


def _interpretations(world, text):
    prediction = Engine(world).interact(text).predictions[0]
    return tuple(slot_interpretations(world, prediction))


def _bindings(world, text):
    (bindings,) = _interpretations(world, text)
    return bindings


def _effects(world, binding):
    return list(
        binding.contributions(world.space, exclude_roots=frozenset({"grammar"}))
    )


def test_same_axis_keeps_distinct_values_on_an_unmodified_noun(with_modifier):
    cup = with_modifier.concepts["cup"]
    assert cup.shape.slot_count == 0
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


def test_modifier_alternatives_retain_their_own_evidence_and_share_the_relation(
    with_modifier,
):
    rows = _interpretations(with_modifier, "red cup at kitchen")
    assert len(rows) == 2
    scores = {}
    for modifier, relation in rows:
        (target,) = modifier.targets
        (match,) = modifier.matches
        assert match.position == target.position
        assert match.cue_positions == (modifier.source.position,)
        scores[target.concept.id] = match.score
        assert target in relation.targets
        assert [t.concept.id for t in relation.targets] == ["cup", "kitchen"]
        assert len(relation.matches) == 3
        assert _effects(with_modifier, modifier)[0].axis == "color_value"
    assert scores["cup"] > scores["kitchen"] > 0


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
def test_motion_joins_paths_in_observation_order(world, phrase, first, second, place):
    rows = _interpretations(world, f"cup move {phrase}")
    joint = [row for row in rows if all(b.targets for b in row)]
    assert len(joint) == 2
    for motion, earlier, later in joint:
        assert [x.concept.id for x in motion.targets] == ["cup", first, second]
        assert earlier.targets[0] == motion.source
        assert [x.concept.id for x in later.targets] == ["move", place]
    assert {row[1].targets[1].concept.id for row in joint} == {"garden", "kitchen"}
    for motion, earlier, _ in rows:
        assert (earlier.source in motion.candidates) == (
            motion.source in earlier.candidates
        )


def test_lexical_senses_share_shapes_independently_of_meaning(world):
    assert all(
        world.concepts[k].shape != Concept.shape for k in world.lexicon.concept_ids
    )
    senses = {s.concept_id for s in world.lexicon.lookup("key")}
    assert {world.concepts[k].shape.slot_count for k in senses} == {0, 1}
    adjective = world.concepts["red"].shape
    assert adjective is world.concepts["blue"].shape
    assert adjective is world.concepts["key_importance"].shape
    assert adjective.parent.id == "modifier"
    assert adjective.declared_slots is None
    assert adjective.slot_count == 1
    assert world.concepts["at"].shape.slot_count == 2
    assert world.concepts["move"].shape.slot_count == 3
