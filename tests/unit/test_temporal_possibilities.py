from dataclasses import replace
from math import isclose

import numpy as np

from slang.inference import InferencePolicy
from slang.inference._grounding import _Ancestry, candidate_support, context_support
from slang.inference._temporal import _Cluster, _Possibility, build_temporal_hierarchy
from slang.inference._temporal_feedback import evaluate_temporal_feedback
from slang.language import LexicalSense
from slang.memory import certain
from slang.scoring import ContextEvidence, ContextFit
from slang.semantic import Specificity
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


def test_feedback_preserves_lexical_and_composite_possibilities() -> None:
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
    options = refined.levels[1][0].options
    assert [option.prior for option in options] == [0.5, 0.5]


def test_conditional_match_keeps_prior_separate_from_affinity() -> None:
    cue = _vector(cue=1)
    space = SemanticSpace([Concept("cue", _vector()), Concept("value", _vector())])
    policy = InferencePolicy(window_size=1, distance_decay=1)
    hierarchy = build_temporal_hierarchy(
        ((LexicalSense("cue", 0.5),), certain("value"), certain("cue")),
        3, space, {"cue": cue, "value": _vector(value=1)}, CompositionProjection(), (), policy,
    )
    support = context_support(hierarchy.levels[0], {0, 1, 2}, 3, {0, 1, 2}, 0, policy, None)
    assert hierarchy.levels[0][0].options[0].prior == 0.5
    assert support[1].support.tolist() == [1]


def test_support_requires_one_consistent_parent_interpretation() -> None:
    def leaf(position: int, name: str) -> _Possibility:
        return _Possibility(_vector(kind=1), 0.5, ((position, name),))

    def pair(left: _Possibility, right: _Possibility) -> _Possibility:
        return _Possibility(
            _vector(kind=1), 0.25, left.sources + right.sources, (left, right),
        )

    a, b = leaf(0, "a"), leaf(0, "b")
    x, y = leaf(1, "x"), leaf(1, "y")
    parent = _Cluster((0, 1), (pair(a, x), pair(b, y)), (0, 1))
    ancestry = _Ancestry.descend((parent,), None)

    assert ancestry.transfer(a, x, decay=1) == 1
    assert ancestry.transfer(a, y, decay=1) == 0.0


def test_window_discounts_noise_and_preserves_unequal_option_counts() -> None:
    from slang.inference._temporal import _PairAffinity
    from slang.semantics import TemporalElement, TemporalLink, TemporalSequence

    space = SemanticSpace([Concept(name, _vector()) for name in ("a", "b")])
    pattern = TemporalSequence("near", 0, (TemporalElement(_vector(a=1)), TemporalElement(_vector(b=1))), (TemporalLink(0.7),))
    a = _Possibility(_vector(a=1), 1, ((0, "a"),))
    b = _Possibility(_vector(b=1), 1, ((1, "b"),))
    nodes = (_Cluster((0,), (a,)), _Cluster((1,), (a, b)), _Cluster((3,), (b,)))
    near, far = _PairAffinity(nodes, space, (pattern,), 0).window_scores(0, 1, 3)
    assert near.tolist() == [[1, 0.7]]
    assert 0 < far.item() < near[0, 1]


def test_recursive_alignment_distinguishes_equal_parents_by_grandchildren() -> None:
    from slang.inference._temporal import _Hierarchy
    from slang.inference._temporal_feedback import _Alignment

    space = SemanticSpace([Concept(name, _vector()) for name in ("a", "b", "kind")])
    leaves = tuple(
        _Cluster((i,), (_Possibility(_vector(**{name: 1}), 1, ((i, name),)),))
        for i, name in enumerate(("a", "b", "a"))
    )
    levels = [leaves]
    for _ in range(2):
        levels.append(tuple(
            _Cluster(node.positions, (
                _Possibility(_vector(kind=1), 1, node.options[0].sources, node.options),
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
            _Cluster((i,), (_Possibility(_vector(**{name: 1}), 1, ((i, name),)),))
            for i, name in zip(positions, ("cue", "value", "cue"), strict=True)
        )
        args = nodes, set(range(3)), hole, set(positions), 0, policy, None
        # Two cues are requested after excluding the target. Only one can transfer.
        assert context_support(*args)[1].support.item() == 0.5
        assert context_support(*args, (boundary,))[1].support.item() == 0


def test_abstract_cue_contributes_its_specificity_without_a_direct_match() -> None:
    space = SemanticSpace([
        Concept("shared", _vector(), specificity=0.4),
        Concept("left", _vector(shared=1)),
        Concept("right", _vector(shared=1)),
        Concept("other", _vector()),
        Concept("target", _vector()),
    ])
    profiles = {
        key: tuple(space.project_concept(key, depth) for depth in (0, 1))
        for key in space.concepts
    }
    specificity = Specificity(space, profiles, 1)

    def evidence(reference: str):
        nodes = tuple(
            _Cluster((pos,), (_Possibility(profiles[key][0], 1, ((pos, key),)),))
            for pos, key in ((0, reference), (1, "target"), (3, "right"))
        )
        return context_support(
            nodes, {0, 1, 2}, 4, {0, 1, 3}, 0, InferencePolicy(distance_decay=1),
            None, (2,), specificity=specificity,
        )[1]

    abstract = evidence("left")
    assert abstract.fits[0].agreement == 1
    assert abstract.support.item() == 0.4
    assert evidence("right").support.item() == specificity.weights["right"]
    assert evidence("other").support.item() == 0


def test_importance_weights_compare_distinct_anchors_across_observation_runs() -> None:
    # Each run has one of the two query cues. Both have perfect local similarity.
    nodes = tuple(
        _Cluster((pos,), (_Possibility(_vector(**{key: 1}), 1, ((pos, key),)),))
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
        _Cluster((i,), (_Possibility(_vector(root=1), 1, ((i, word),)),), (i,))
        for i, word in enumerate(words)
    )
    policy = InferencePolicy(window_size=1, beam_width=2)
    support = np.zeros(len(words))
    positions = set(range(len(words)))
    assert 0 in refine_context(clusters, support, len(words), policy, positions)
    assert 0 not in refine_context(clusters, support, len(words), policy, positions - {0})
    support[2] = 1
    assert 0 not in refine_context(clusters, support, len(words), policy, positions)


def test_projected_links_keep_distinct_weights_and_discount_noise() -> None:
    from slang.inference._temporal import _PairAffinity
    from slang.semantics import TemporalElement, TemporalLink, TemporalSequence

    names = ("a", "b", "c")
    space = SemanticSpace([
        *(Concept(name, _vector()) for name in names),
        *(Concept(name + "_child", _vector(**{name: 1})) for name in names),
    ])
    pattern = TemporalSequence(
        "path", 1, tuple(TemporalElement(_vector(**{name: 1})) for name in names),
        (TemporalLink(0.7), TemporalLink(0.4)),
    )
    nodes = tuple(
        _Cluster((i,), (_Possibility(_vector(**{name + "_child": 1}), 1, ((i, name),)),))
        for i, name in enumerate(("a", "b", "c", "c"))
    )
    affinity = _PairAffinity(nodes, space, (pattern,), 0)
    near, far = affinity.window_scores(1, 2, 4)
    assert 0 < far.item() < near.item() and isclose(near.item(), 0.4)
    assert isclose(affinity.scores(0, 1).item(), 0.7)
    assert affinity.scores(1, 3).item() == far.item()


def test_discrete_assignments_keep_priors_and_bound_expansion() -> None:
    from slang.possibility import assignments

    row = (("a", 0.8), ("b", 0.2))
    assert assignments([row, row], 4) == (("a", "a"), ("a", "b"), ("b", "a"), ("b", "b"))
    assert assignments([row] * 50, 1) == (("a",) * 50,)


def test_reuse_follows_the_full_layout_and_rechecks_exclusions() -> None:
    space = SemanticSpace([Concept("kind", _vector())])
    context = (certain("item"),) * 4
    args = (
        context, len(context), space, {"item": _vector(kind=1)}, CompositionProjection(),
        (), InferencePolicy(),
    )
    cache = {}
    first = build_temporal_hierarchy(*args, cache=cache)
    excluded = {first.merges[0].key}
    changed = build_temporal_hierarchy(*args, excluded=excluded, cache=cache)
    assert changed.signature != first.signature
    assert changed == build_temporal_hierarchy(*args, excluded=excluded)
    assert first == build_temporal_hierarchy(*args, cache=cache)


def test_pair_batches_keep_option_boundaries_and_direction() -> None:
    from slang.inference._temporal import _PairAffinity
    from slang.temporal import TemporalElement, TemporalLink, TemporalSequence

    space = SemanticSpace([Concept(name, _vector()) for name in ("a", "b")])
    pattern = TemporalSequence(
        "directed", 0, (TemporalElement(_vector(a=1)), TemporalElement(_vector(b=1))),
        (TemporalLink(0.7),),
    )
    a = _Possibility(_vector(a=1), 1, ((0, "a"),))
    b = _Possibility(_vector(b=1), 1, ((1, "b"),))
    for options in ((b,), (a, b)):
        nodes = (_Cluster((0,), (a,)), _Cluster((1,), options), _Cluster((3,), (b,)))
        affinity = _PairAffinity(nodes, space, (pattern,), 0)
        pairs = [(0, 1), (1, 0), (0, 2)]
        for (i, j), scores in zip(pairs, affinity.pair_scores(pairs), strict=True):
            assert scores.tolist() == affinity.scores(i, j).tolist()


def test_shared_endpoints_pool_distinct_weights_and_keep_explicit_zero_evidence() -> None:
    from slang.inference._sequences import _SequenceIndex
    from slang.temporal import TemporalElement, TemporalLink, TemporalSequence

    cue = _vector(cue=1, contrast=0)
    value = _vector(value=1)
    projections = {
        "input": (cue,), "output": (value,), "zero": (_vector(contrast=0),),
        "absent": (_vector(unrelated=1),),
    }
    patterns = tuple(
        TemporalSequence(
            name, 0, (TemporalElement(cue), TemporalElement(value)),
            (TemporalLink(weight),),
        )
        for name, weight in (("weak", 0.5), ("strong", 1.0), ("tie", 1.0))
    )
    weights = {"cue": 1, "contrast": 1, "value": 1, "unrelated": 1}
    index = _SequenceIndex(patterns, projections, ("output",), 0.7, weights)
    result = index.match((certain("input"),), 1)
    pool = result.completions["output"]
    assert {p.pattern for p in pool.contributions} == {"weak", "strong"}
    without_alias = _SequenceIndex(patterns[:2], projections, ("output",), 0.7, weights)
    assert without_alias.match((certain("input"),), 1).completions["output"] == pool
    assert 0.5 * 0.8 < pool.score < 0.8
    matches = index.match((certain("zero"), certain("output")), 2)
    assert (0, "zero") in matches.matches
    missing = index.match((certain("absent"), certain("output")), 2)
    assert (0, "absent") not in missing.matches


def test_distinct_lexical_ids_never_pool_support_even_with_identical_properties():
    vector = _vector(kind=1)
    keys = ("first", "second", "unseen")
    space = SemanticSpace([Concept("kind", _vector()), *(Concept(k, vector) for k in keys)])
    specificity = Specificity(space, {k: (vector,) for k in keys}, 0)
    clusters = tuple(
        _Cluster((i,), (_Possibility(vector, 1, ((i, key),)),))
        for i, key in enumerate(keys[:2])
    )
    evidence = tuple(
        ContextEvidence(np.array([score]), (ContextFit(1, 1, 1),)) for score in (0.9, 0.1)
    )
    results = candidate_support(
        clusters, evidence, (vector,) * 3, InferencePolicy(), specificity, keys,
    )
    np.testing.assert_allclose([score for score, _ in results], [0.9, 0.1, 0])
    assert results[2][1] == ContextFit()
