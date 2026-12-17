from dataclasses import replace

import pytest

from slang.inference import InferencePolicy, Predictor
from slang.inference._temporal import _Cluster, _Hierarchy, _Possibility
from slang.language import LexicalSense
from slang.memory import DialogueSymbols, certain
from slang.scoring import assess
from slang.semantic import SemanticFit
from slang.semantics import (
    CompositionProjection,
    Concept,
    SemanticSpace,
    SemanticVector,
    TemporalElement,
    TemporalLink,
    TemporalSequence,
)
from slang.temporal import Alignment, Observation

_SYMBOLS = DialogueSymbols("@input", "@output", "@end")


def _predictor(
    *patterns: TemporalSequence, policy: InferencePolicy = InferencePolicy(),
    cue_specificity: float | None = None,
) -> Predictor:
    concepts = [
        Concept("root", SemanticVector({})),
        Concept("signal", SemanticVector({"root": 1.0})),
        Concept("answer", SemanticVector({"root": 1.0})),
        Concept("other_kind", SemanticVector({"root": 1.0})),
        Concept("red_kind", SemanticVector({"answer": 1.0})),
        Concept("blue_kind", SemanticVector({"answer": 1.0})),
        Concept("cue_kind", SemanticVector({"signal": 1.0}), specificity=cue_specificity),
        *(Concept(name, SemanticVector({f"{name}_kind": 1.0}))
          for name in ("red", "blue", "cue", "other")),
        Concept("boundary", SemanticVector({})),
        Concept("@output", SemanticVector({"boundary": 1})),
        *(Concept(name, SemanticVector({})) for name in ("@end", "@input")),
    ]
    return Predictor(
        SemanticSpace(concepts), patterns,
        ("red", "blue", "cue", "other", "@end"), _SYMBOLS,
        CompositionProjection(), policy,
    )


def _pattern(
    before: str, after: str, *, depth: int = 1, weight: float = 0.9,
) -> TemporalSequence:
    return TemporalSequence(
        f"{before}-{after}", depth,
        (TemporalElement(SemanticVector({before: 1.0})), TemporalElement(SemanticVector({after: 1.0}))),
        (TemporalLink(weight),),
    )


def test_unobserved_lexical_concepts_are_candidates() -> None:
    predictor = _predictor(_pattern("signal", "answer"))
    result = predictor.predict((certain("cue"),))

    assert {candidate.concept_id for candidate in result.candidates} == {"red", "blue"}
    assert result.selected is None
    assert all(candidate.pattern_score == pytest.approx(0.9 * 0.8) for candidate in result.candidates)
    assert all(candidate.context_support == 0.0 for candidate in result.candidates)


def test_future_observation_supports_preceding_missing_position() -> None:
    predictor = _predictor(_pattern("signal", "answer"))
    result = predictor.predict(((), certain("red")), position=0)

    assert result.selected is not None
    assert result.selected.concept_id == "cue"
    assert result.selected.evidence == "signal-answer"
    # The same ordered data does not imply the reverse order.
    reversed_result = predictor.predict((certain("red"),))
    assert reversed_result.selected is None


def test_clustering_can_merge_nonadjacent_elements() -> None:
    predictor = _predictor(
        _pattern("signal", "answer", weight=0.5),
        policy=replace(InferencePolicy(), semantic_levels=1, window_size=3, feedback_iterations=0),
    )
    result = predictor.predict((
        certain("cue"), certain("other"), certain("cue"), (), certain("red"),
    ), position=3)

    assert result.levels
    assert (0, 2) in result.levels[0].temporal_clusters
    assert all(len(cluster) == 1 for cluster in result.levels[-1].temporal_clusters)
    assert 3 not in {i for cluster in result.levels[0].temporal_clusters for i in cluster}


def test_coarse_groups_retain_distinct_fine_candidates() -> None:
    predictor = _predictor(
        _pattern("signal", "answer"),
        policy=replace(InferencePolicy(), beam_width=1),
    )
    result = predictor.predict((certain("cue"),))

    assert result.retrieved == 2
    assert {g.members for g in result.levels[0].retained} == {("red",), ("blue",)}
    assert {candidate.concept_id for candidate in result.candidates} == {"red", "blue"}
    assert result.levels[0].retained[0].fine_score == pytest.approx(0.45 * 0.8)


def test_retrieval_limit_and_prior_are_respected() -> None:
    predictor = _predictor(
        _pattern("signal", "answer"),
        policy=replace(InferencePolicy(), retrieval_limit=1),
    )
    result = predictor.predict(((LexicalSense("cue", 0.5), LexicalSense("other", 0.5)),))

    assert result.retrieved == 1
    assert result.selected is not None
    assert result.selected.pattern_score == pytest.approx(0.45 * 0.8)


def test_noise_discount_has_no_per_edge_cutoff() -> None:
    with pytest.raises(ValueError, match="Edge weight"):
        TemporalLink(0)
    predictor = _predictor(_pattern("signal", "answer"))
    scores = []
    for gap in (0, 1, 5):
        context = (certain("cue"),) + (certain("other"),) * gap
        result = predictor.predict(context)
        scores.append(result.candidates[0].pattern_score)
    assert scores[0] > scores[1] > scores[2] > 0


def test_feedback_explores_another_composition() -> None:
    predictor = _predictor(
        _pattern("signal", "answer", weight=0.5),
        policy=replace(InferencePolicy(), semantic_levels=1, window_size=3, feedback_iterations=2),
    )
    result = predictor.predict((
        certain("cue"), certain("other"), certain("cue"), (), certain("red"),
    ), position=3)

    assert len(result.refinements) == 3
    assert len({item.temporal_clusters for item in result.refinements}) > 1
    assert result.evaluated_groups == sum(item.evaluated_groups for item in result.refinements)
    selected = result.refinements[result.selected_iteration]
    assert selected.best_score == max(item.best_score for item in result.refinements)
    assert result.levels[0].temporal_clusters == selected.temporal_clusters[-1]


def test_feedback_can_be_disabled() -> None:
    predictor = _predictor(
        _pattern("signal", "answer"),
        policy=replace(InferencePolicy(), feedback_iterations=0),
    )
    result = predictor.predict((certain("cue"),))
    assert len(result.refinements) == 1
    assert result.selected_iteration == 0


def test_parent_composition_changes_the_winner_with_identical_leaves() -> None:
    predictor = _predictor(
        _pattern("signal", "answer"), policy=InferencePolicy(window_size=2),
    )
    words = ("cue", "red", "blue", "other", "cue")
    leaves = tuple(
        _Cluster((i,), (_Possibility(SemanticVector({f"{word}_kind": 1}), 1, ((i, word),)),))
        for i, word in enumerate(words)
    )

    def score(groups: tuple[tuple[int, ...], ...]) -> dict[str, float]:
        levels = [leaves]
        # Hold all coarse vectors and priors constant; only membership varies.
        for partitions in (groups, tuple((i,) for i in range(len(groups)))):
            parents = []
            for indices in partitions:
                children = tuple(levels[-1][i].options[0] for i in indices)
                sources = tuple(s for child in children for s in child.sources)
                option = _Possibility(SemanticVector({"root": 1}), 1, sources, children)
                parents.append(_Cluster(tuple(i for i, _ in sources), (option,), indices))
            levels.append(tuple(parents))
        result = predictor._evaluate(
            _Hierarchy(tuple(levels)), ("red", "blue"), len(words), set(range(len(words))), {}, predictor._sequences.match(tuple(certain(w) for w in words), len(words)),
        )
        return result.fine_scores

    with_red = score(((0, 1), (2,), (3,), (4,)))
    with_blue = score(((0, 2), (1,), (3,), (4,)))
    assert with_red["red"] > with_red["blue"]
    assert with_blue["blue"] > with_blue["red"]


def _sequence(importance: float = 1.0) -> TemporalSequence:
    return TemporalSequence(
        "sequence", 0,
        (
            TemporalElement(SemanticVector({"cue_kind": 1}), importance),
            TemporalElement(SemanticVector({"red_kind": 1})),
            TemporalElement(SemanticVector({"blue_kind": 1})),
        ),
        (TemporalLink(1), TemporalLink(0.8)),
    )


@pytest.mark.parametrize("position", [0, 1, 2])
def test_sequence_scores_any_missing_position(position: int) -> None:
    words = ("cue", "red", "blue")
    context = tuple(certain(word) if i != position else () for i, word in enumerate(words))
    result = _predictor(_sequence()).predict(context, position)
    assert result.selected is not None
    assert result.selected.concept_id == words[position]
    assert result.selected.pattern_score == pytest.approx(0.9 * 2 / 2.25)
    assert result.selected.evidence == "sequence"


def test_importance_discounts_uncertainty_only_within_its_pattern() -> None:
    context = ((LexicalSense("cue", 0.25), LexicalSense("other", 0.75)), (), certain("red"))
    result = _predictor(_sequence(0.5)).predict(context)
    weighted = result.candidates[0].pattern_fit.contributions[0]
    uniform = _predictor(_sequence()).predict(context).candidates[0].pattern_fit.contributions[0]
    assert weighted.prior == pytest.approx((0.25 * 0.5 + 1) / 1.5)
    assert uniform.prior == pytest.approx(0.625)
    assert weighted.noise == uniform.noise == 1
    assert weighted.score > uniform.score


def test_reversed_observations_cannot_form_a_complete_path() -> None:
    result = _predictor(_sequence()).predict((certain("red"), certain("cue")))
    assert result.selected is None
    assert all(p.missing for c in result.candidates for p in c.pattern_fit.contributions)


@pytest.mark.parametrize("importance", [0, -1, 1.1, float("nan")])
def test_invalid_sequence_importance(importance: float) -> None:
    with pytest.raises(ValueError, match="Importance"):
        _sequence(importance)


def test_only_participating_senses_receive_local_importance() -> None:
    predictor = _predictor(_sequence(0.25), _pattern("answer", "signal"))
    ambiguous = (LexicalSense("cue", 0.5), LexicalSense("other", 0.5))
    result = predictor.predict((ambiguous, certain("red"), certain("blue")))
    assert [(m.position, m.concept_id, m.importance) for m in result.element_matches] == [
        (0, "cue", 0.25), (1, "red", 1), (2, "blue", 1),
    ]
    partial = predictor.predict((ambiguous, certain("blue")))
    assert {m.concept_id for m in partial.element_matches} == {"cue", "blue"}
    assert all(m.score < 0.5 for m in partial.element_matches)


@pytest.mark.parametrize("specificity", [0.1, 0.5, 1.0])
def test_exact_repetition_uses_leaf_specificity_independent_of_parent(specificity: float) -> None:
    policy = InferencePolicy(distance_decay=1.0, feedback_iterations=0)
    predictor = _predictor(
        _pattern("signal", "answer", weight=0.5), policy=policy, cue_specificity=specificity,
    )
    result = predictor.predict(tuple(certain(word) for word in ("cue", "red", "@input", "cue")))
    red = next(item for item in result.candidates if item.concept_id == "red")
    # The cue itself is a leaf. Its parent's explicit specificity must not leak in.
    leaf = 1 - 1 / len(predictor._space.concepts)
    assert red.context_support == pytest.approx(leaf)
    assert red.score == pytest.approx(red.pattern_score * (1 + leaf) / 2)


def test_completion_requires_sufficient_observed_membership() -> None:
    pattern = _pattern("signal", "answer")
    cue = TemporalElement(SemanticVector({"signal": 1, "other_kind": 1}))
    partial = replace(pattern, elements=(cue, pattern.elements[-1]))
    context = (certain("cue"),)
    assert not _predictor(partial).predict(context).candidates
    policy = InferencePolicy(minimum_agreement=0.5)
    result = _predictor(partial, policy=policy).predict(context)
    assert result.candidates[0].pattern_score == pytest.approx(pattern.links[0].weight * 0.75 * 0.8)


def test_control_as_an_explicit_element_with_distinct_links() -> None:
    pattern = TemporalSequence(
        "dialogue", 0,
        tuple(TemporalElement(SemanticVector({axis: 1}))
              for axis in ("cue_kind", "boundary", "red_kind")),
        (TemporalLink(0.5), TemporalLink(0.8)),
    )
    with pytest.raises(ValueError, match="one link"):
        replace(pattern, links=pattern.links[:1])
    predictor = _predictor(pattern)
    cue = (certain("cue"),)
    # Either cue alone supplies the same partial evidence, regardless of its role.
    missing_boundary = predictor.predict(cue).candidates[0]
    boundary_only = predictor.predict((certain("@output"),)).candidates[0]
    assert missing_boundary.concept_id == boundary_only.concept_id == "red"
    assert missing_boundary.pattern_score == pytest.approx(boundary_only.pattern_score)
    assert missing_boundary.pattern_fit.contributions[0].missing == 1
    result = predictor.predict((*cue, certain("other"), certain("@output")))
    evidence = result.candidates[0].pattern_fit.contributions[0]
    assert 0 < missing_boundary.pattern_score < evidence.score
    assert evidence.strength == pytest.approx((0.5 + 0.8) / 2)
    assert evidence.noise == 1
    after = predictor.predict((*cue, certain("@output"), certain("other")))
    assert after.candidates[0].pattern_score == pytest.approx(evidence.score)
    assert not predictor.predict((*cue, certain("@output"), certain("@end"))).candidates


def test_context_cannot_promote_a_weak_pattern_above_its_weight() -> None:
    weight = 0.001
    predictor = _predictor(_pattern("signal", "answer", weight=weight))
    result = predictor.predict(tuple(certain(w) for w in ("cue", "red", "@input", "cue")))
    assert result.candidates[0].context_support > 0
    assert result.candidates[0].score <= weight
    assert result.selected is None


def test_surrounding_evidence_is_independent_of_the_focal_sense() -> None:
    predictor = _predictor(_sequence())
    alternatives = (LexicalSense("red", 0.2), LexicalSense("other", 0.8))
    result = predictor.predict((certain("cue"), alternatives, certain("blue")))
    traces = [t for path in result.alternatives for t in path.interpretations
              if t.position == 1 and t.element == 1]
    assert len(traces) == 2
    assert traces[0].surroundings == traces[1].surroundings
    assert traces[0].support == traces[1].support == pytest.approx(0.9)
    assert traces[0].fit != traces[1].fit


def test_each_ambiguous_assignment_matches_its_standalone_prediction() -> None:
    predictor = _predictor(_pattern("signal", "answer"))
    row = (LexicalSense("cue", 0.6), LexicalSense("other", 0.4))
    result = predictor.predict((row, certain("red"), certain("@input"), row))
    assert len(result.alternatives) == 4
    by_id = {s.concept_id: s for s in row}
    for path in result.alternatives:
        (i, left), (j, right) = path.choices
        assert (i, j) == (0, 3)
        fixed = ((by_id[left],), certain("red"), certain("@input"), (by_id[right],))
        alone = predictor.predict(fixed)
        assert path.candidates == alone.candidates
        assert path.levels == alone.levels
        assert path.senses == alone.senses
    assert result.candidates in [path.candidates for path in result.alternatives]


def test_observed_subtype_connects_different_endpoints_across_depths() -> None:
    # "red" realizes both the specific red_kind and the broader answer.
    first = _pattern("signal", "answer", weight=1)
    last = _pattern("red_kind", "blue_kind", depth=0, weight=1)
    direct = replace(_sequence(), links=(TemporalLink(1), TemporalLink(1)))
    context = (certain("cue"), certain("red"))

    def blue(*patterns):
        prediction = _predictor(*patterns).predict(context)
        return next(c for c in prediction.candidates if c.concept_id == "blue")

    short = blue(last)
    joined = blue(first, last)
    whole = blue(direct)
    assert short.pattern_score < joined.pattern_score < whole.pattern_score
    assert {p.pattern: p.indirect for p in joined.pattern_fit.contributions} == {first.id: 0, last.id: 1}
    assert whole.pattern_fit.contributions[0].indirect == 0
    combined = blue(direct, first, last)
    assert len(combined.pattern_fit.contributions) == 3
    assert joined.pattern_score < combined.pattern_score < whole.pattern_score
    assert blue(first, last, replace(last, id="alias")) == joined


def test_shared_paths_do_not_link_disjoint_observations_or_cross_controls() -> None:
    first = _pattern("signal", "answer")
    last = _pattern("red_kind", "blue_kind", depth=0)
    predictor = _predictor(first, last)
    context = tuple(certain(w) for w in ("cue", "blue", "@input", "red"))
    result = predictor.predict(context)
    blue = next(c for c in result.candidates if c.concept_id == "blue")
    assert blue.pattern_fit.contributions[0].indirect == 0


def test_missing_nodes_lower_support_without_penalizing_the_hole() -> None:
    predictor = _predictor(_sequence())
    full = predictor.predict((certain("cue"), certain("red")))
    partial = predictor.predict((certain("red"),))
    assert partial.candidates[0].concept_id == full.selected.concept_id == "blue"
    assert 0 < partial.candidates[0].pattern_score < full.selected.pattern_score
    assert full.selected.pattern_fit.contributions[0].missing == 0
    assert partial.candidates[0].pattern_fit.contributions[0].missing == 1


def test_omitted_weight_enters_completeness_once() -> None:
    observed = Observation(position=0, fit=SemanticFit(1, 1), prior=1, weight=1)
    path = Alignment(index=2, position=1, observations=(observed,), missing=0.5, noise=0)
    fit = assess(_sequence(importance=0.5), path)
    assert fit.completeness == pytest.approx(1 / (1 + path.missing))


@pytest.mark.parametrize("schedule", [(), (0, 1, 1, 2), (2,)])
def test_semantic_projection_is_independent_of_temporal_merge_count(schedule) -> None:
    predictor = _predictor(
        _pattern("signal", "answer"),
        policy=InferencePolicy(semantic_levels=2, temporal_projections=schedule),
    )
    result = predictor.predict((certain("cue"), certain("cue")))
    assert tuple(level.semantic_depth for level in reversed(result.levels)) == (0, *schedule)
    assert tuple(level.depth for level in reversed(result.levels)) == tuple(range(len(schedule) + 1))
    assert {c.concept_id for c in result.candidates} == {"red", "blue"}
