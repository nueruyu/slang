from dataclasses import replace

from slang.inference import InferencePolicy
from slang.inference._grounding import _Ancestry, context_support
from slang.inference._temporal import _Cluster, _Possibility, build_temporal_hierarchy
from slang.inference._temporal_feedback import evaluate_temporal_feedback
from slang.language import LexicalSense
from slang.memory import certain
from slang.semantics import (
    CompositionProjection,
    Concept,
    SemanticSpace,
    SemanticVector,
)


def _vector(**coordinates: float) -> SemanticVector:
    return SemanticVector(coordinates)


def test_composite_keeps_the_child_interpretations_that_share_a_coarse_vector() -> None:
    space = SemanticSpace([
        Concept("kind", _vector()),
        Concept("red", _vector(kind=1)),
        Concept("blue", _vector(kind=1)),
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
        Concept("kind", _vector()),
        Concept("red", _vector(kind=1)),
        Concept("blue", _vector(kind=1)),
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


def test_threshold_checks_affinity_before_discounting_an_ambiguous_match() -> None:
    cue = _vector(cue=1)
    space = SemanticSpace([Concept("cue", _vector()), Concept("value", _vector())])
    policy = InferencePolicy(window_size=1, distance_decay=1)
    hierarchy = build_temporal_hierarchy(
        ((LexicalSense("cue", 0.5),), certain("value"), certain("cue")),
        3, space, {"cue": cue, "value": _vector(value=1)}, CompositionProjection(), (), policy,
    )
    support = context_support(hierarchy.levels[0], {0, 1, 2}, 3, {0, 1, 2}, 0, policy, None)
    assert support[1].support.tolist() == [0.5]


def test_support_requires_one_consistent_parent_interpretation() -> None:
    def leaf(position: int, name: str) -> _Possibility:
        return _Possibility(_vector(kind=1), 0.5, 0.5, ((position, name),))

    def pair(left: _Possibility, right: _Possibility) -> _Possibility:
        return _Possibility(
            _vector(kind=1), 0.5, 0.25, left.sources + right.sources, (left, right),
        )

    a, b = leaf(0, "a"), leaf(0, "b")
    x, y = leaf(1, "x"), leaf(1, "y")
    parent = _Cluster((0, 1), (pair(a, x), pair(b, y)), (0, 1))
    ancestry = _Ancestry.descend((parent,), None)

    assert ancestry.transfer(a, x, decay=1) == 0.5
    assert ancestry.transfer(a, y, decay=1) == 0.0


def test_window_preserves_distance_masks_and_unequal_option_counts() -> None:
    from slang.inference._temporal import _PairAffinity
    from slang.semantics import TemporalElement, TemporalLink, TemporalSequence

    space = SemanticSpace([Concept(name, _vector()) for name in ("a", "b")])
    pattern = TemporalSequence("near", 0, (TemporalElement(_vector(a=1)), TemporalElement(_vector(b=1))), (TemporalLink(1, 1, 0.7),))
    a = _Possibility(_vector(a=1), 1, 1, ((0, "a"),))
    b = _Possibility(_vector(b=1), 1, 1, ((1, "b"),))
    nodes = (_Cluster((0,), (a,)), _Cluster((1,), (a, b)), _Cluster((3,), (b,)))
    near, far = _PairAffinity(nodes, space, (pattern,), 0).window_scores(0, 1, 3)
    assert near.tolist() == [[1, 0.7]]
    assert far.tolist() == [[0]]


def test_recursive_alignment_distinguishes_equal_parents_by_grandchildren() -> None:
    from slang.inference._temporal import _Hierarchy
    from slang.inference._temporal_feedback import _Alignment

    space = SemanticSpace([Concept(name, _vector()) for name in ("a", "b", "kind")])
    leaves = tuple(
        _Cluster((i,), (_Possibility(_vector(**{name: 1}), 1, 1, ((i, name),)),))
        for i, name in enumerate(("a", "b", "a"))
    )
    levels = [leaves]
    for _ in range(2):
        levels.append(tuple(
            _Cluster(node.positions, (
                _Possibility(_vector(kind=1), 1, 1, node.options[0].sources, node.options),
            ), (index,))
            for index, node in enumerate(levels[-1])
        ))
    alignment = _Alignment(_Hierarchy(tuple(levels)), space, (), 0.5)
    assert alignment.scores(2, 0, 2).item() == 1
    assert alignment.scores(2, 0, 1).item() == 0.75


def test_explicit_boundaries_block_transfer_but_missing_positions_do_not() -> None:
    policy = InferencePolicy(window_size=4, distance_decay=1)
    for hole, boundary in ((0, 4), (6, 2)):
        positions = (1, 3, 5)
        nodes = tuple(
            _Cluster((i,), (_Possibility(_vector(**{name: 1}), 1, 1, ((i, name),)),))
            for i, name in zip(positions, ("cue", "value", "cue"), strict=True)
        )
        args = nodes, set(range(3)), hole, set(positions), 0, policy, None
        assert context_support(*args)[1].support.item() == 1
        assert context_support(*args, (boundary,))[1].support.item() == 0


def test_importance_weights_compare_distinct_anchors_across_observation_runs() -> None:
    # Each run has one of the two query cues. Both have perfect local similarity.
    nodes = tuple(
        _Cluster((pos,), (_Possibility(_vector(**{key: 1}), 1, 1, ((pos, key),)),))
        for pos, key in [(0, "a"), (1, "x"), (3, "b"), (4, "y"), (6, "a"), (7, "b")]
    )
    support = context_support(
        nodes, set(range(6)), 8, {0, 1, 3, 4, 6, 7}, 0,
        InferencePolicy(distance_decay=1), None, (2, 5), {(6, "a"): 0.25, (7, "b"): 0.75},
    )
    assert support[1].support.item() == 0.25
    assert support[3].support.item() == 0.75
    assert support[1].fits[0].agreement == support[3].fits[0].agreement == 1
    assert support[1].fits[0].coverage == 0.25
    assert support[3].fits[0].coverage == 0.75


def test_temporal_mean_tracks_each_leaf_and_ignores_absent_coordinates():
    space = SemanticSpace([Concept(axis, _vector()) for axis in ("kind", "detail")])
    vectors = {
        "first": _vector(kind=1, detail=1),
        "second": _vector(kind=1),
        "third": _vector(kind=1, detail=0),
    }
    hierarchy = build_temporal_hierarchy(
        tuple(certain(word) for word in vectors), 3, space, vectors,
        CompositionProjection(), (), InferencePolicy(semantic_levels=2),
        importance={(0, "first"): 0.25, (2, "third"): 0.75},
    )
    group, = hierarchy.levels[2]
    assert group.options[0].vector.coordinates == {"kind": 1, "detail": 0.25}


def test_joint_layout_preserves_local_pairs_against_crossing_similarity():
    from slang.inference._temporal import _layout, _Merge

    def proposal(i, j, score):
        return _Merge((1, (i,), (j,)), i, j, score, score)

    outer = [proposal(0, 1, 0.6), proposal(2, 3, 0.6)]
    competing = [proposal(1, 2, 0.9), proposal(0, 2, 1), proposal(1, 3, 1)]
    assert _layout(4, [*outer, *competing]) == outer


def test_explicit_boundary_blocks_even_identical_cluster_matches():
    space = SemanticSpace([Concept("axis", _vector())])
    hierarchy = build_temporal_hierarchy(
        (certain("x"), certain("boundary"), certain("x")), 3, space,
        {"x": _vector(axis=1), "boundary": _vector(axis=1)},
        CompositionProjection(), (), InferencePolicy(), boundaries=(1,),
    )
    assert all(len(level) == 3 for level in hierarchy.levels)


def test_refinement_recovers_distant_identity_only_when_support_is_tied() -> None:
    import numpy as np

    from slang.inference._grounding import refine_context

    words = ("target", "a", "b", "c", "d", "target")
    clusters = tuple(
        _Cluster((i,), (_Possibility(_vector(root=1), 1, 1, ((i, word),)),), (i,))
        for i, word in enumerate(words)
    )
    policy = InferencePolicy(window_size=1, beam_width=2)
    support = np.zeros(len(words))
    positions = set(range(len(words)))
    assert 0 in refine_context(clusters, support, len(words), policy, positions)
    assert 0 not in refine_context(clusters, support, len(words), policy, positions - {0})
    support[2] = 1
    assert 0 not in refine_context(clusters, support, len(words), policy, positions)


def test_projected_links_keep_distinct_weights_and_ranges_across_windows() -> None:
    from slang.inference._temporal import _PairAffinity
    from slang.semantics import TemporalElement, TemporalLink, TemporalSequence

    names = ("a", "b", "c")
    space = SemanticSpace([
        *(Concept(name, _vector()) for name in names),
        *(Concept(name + "_child", _vector(**{name: 1})) for name in names),
    ])
    pattern = TemporalSequence(
        "path", 1, tuple(TemporalElement(_vector(**{name: 1})) for name in names),
        (TemporalLink(1, 1, 0.7), TemporalLink(2, 2, 0.4)),
    )
    nodes = tuple(
        _Cluster((i,), (_Possibility(_vector(**{name + "_child": 1}), 1, 1, ((i, name),)),))
        for i, name in enumerate(("a", "b", "c", "c"))
    )
    affinity = _PairAffinity(nodes, space, (pattern,), 0)
    assert [x.item() for x in affinity.window_scores(1, 2, 4)] == [0, 0.4]
    assert affinity.scores(0, 1).item() == 0.7
    assert affinity.scores(1, 3).item() == 0.4


def test_parent_comparison_uses_specificity_coverage_and_immutable_priors() -> None:
    from slang.inference._temporal import _Hierarchy

    space = SemanticSpace([Concept(name, _vector()) for name in ("x", "y", "z", "a", "b", "c")])
    policy = InferencePolicy(feedback_weight=1)
    x, y, z = (
        _Possibility(_vector(**{key: 1}), prior, prior, ((i, key),))
        for i, key, prior in ((0, "x", 0.5), (0, "y", 0.5), (1, "z", 1))
    )
    leaves = (_Cluster((0,), (x, y)), _Cluster((1,), (z,)))

    def strength(specificity: float, previous: float) -> float:
        parents = (
            _Cluster((0,), (
                replace(x, vector=_vector(a=1, b=1), children=(x,)),
                replace(y, vector=_vector(c=1), strength=previous, children=(y,)),
            ), (0,)),
            _Cluster((1,), (replace(z, vector=_vector(a=1), children=(z,)),), (1,)),
        )
        weights = dict.fromkeys(space.concepts, specificity)
        result = evaluate_temporal_feedback(_Hierarchy((leaves, parents)), space, (), policy, weights)
        assert result.options[x.key(0)] == x.prior
        return result.options[y.key(0)]

    # Only one of two parent properties is defined. The leaves share no axes.
    assert strength(1, 0.5) == 0.25
    assert strength(0.5, 0.5) == 0.375
    assert strength(0.5, 0.375) == 0.375
