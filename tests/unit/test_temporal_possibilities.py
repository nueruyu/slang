from dataclasses import replace

from slang.inference import InferencePolicy
from slang.inference._temporal import build_temporal_hierarchy
from slang.inference._temporal_feedback import evaluate_temporal_feedback
from slang.language import LexicalSense
from slang.memory import certain
from slang.semantics import Axis, CompositionProjection, SemanticSpace, SemanticVector


def _vector(**coordinates: float) -> SemanticVector:
    return SemanticVector(coordinates)


def test_composite_keeps_the_child_interpretations_that_share_a_coarse_vector() -> None:
    space = SemanticSpace([
        Axis("kind", "Kind", _vector()),
        Axis("red", "Red", _vector(kind=1)),
        Axis("blue", "Blue", _vector(kind=1)),
    ])
    context = (
        (LexicalSense("red", 0.5), LexicalSense("blue", 0.5)),
        certain("red"),
    )
    policy = replace(InferencePolicy(), semantic_levels=1)
    hierarchy = build_temporal_hierarchy(
        context, len(context), space, {"red": _vector(red=1), "blue": _vector(blue=1)},
        CompositionProjection(), (), policy,
    )
    cluster, = hierarchy.levels[1]
    assert cluster.positions == (0, 1)
    assert len(cluster.options) == 2
    assert cluster.options[0].vector == cluster.options[1].vector
    assert {option.sources for option in cluster.options} == {
        ((0, "red"), (1, "red")),
        ((0, "blue"), (1, "red")),
    }
    assert all(len(option.children) == 2 for option in cluster.options)
    assert all(not child.children for option in cluster.options for child in option.children)


def test_lower_level_scores_update_lexical_and_composite_possibilities() -> None:
    space = SemanticSpace([
        Axis("kind", "Kind", _vector()),
        Axis("red", "Red", _vector(kind=1)),
        Axis("blue", "Blue", _vector(kind=1)),
    ])
    context = (
        (LexicalSense("red", 0.5), LexicalSense("blue", 0.5)),
        certain("red"),
    )
    vectors = {"red": _vector(red=1), "blue": _vector(blue=1)}
    policy = replace(InferencePolicy(), semantic_levels=1)
    initial = build_temporal_hierarchy(
        context, len(context), space, vectors, CompositionProjection(), (), policy,
    )
    feedback = evaluate_temporal_feedback(initial, space, (), policy)
    refined = build_temporal_hierarchy(
        context, len(context), space, vectors, CompositionProjection(), (), policy, feedback,
    )
    red, blue = refined.levels[0][0].options
    assert red.prior == blue.prior == 0.5
    assert red.strength > blue.strength
    options = refined.levels[1][0].options
    assert options[0].strength > options[1].strength
