from dataclasses import replace

import pytest

from slang.inference import InferencePolicy, Predictor
from slang.inference._sequences import _SequenceEvidence
from slang.inference._temporal import _Cluster, _Hierarchy, _Possibility
from slang.language import LexicalSense
from slang.memory import DialogueSymbols, certain
from slang.semantics import (
    Axis,
    CompositionProjection,
    Concept,
    SemanticSpace,
    SemanticVector,
    TemporalElement,
    TemporalPattern,
    TemporalSequence,
)

_SYMBOLS = DialogueSymbols("@input", "@output", "@end")


def _predictor(
    *patterns: TemporalPattern | TemporalSequence, policy: InferencePolicy = InferencePolicy(),
    cue_specificity: float | None = None,
) -> Predictor:
    axes = [
        Axis("root", "General", SemanticVector({})),
        Axis("signal", "Signal", SemanticVector({"root": 1.0})),
        Axis("answer", "Answer", SemanticVector({"root": 1.0})),
        Axis("other", "Other", SemanticVector({"root": 1.0})),
        Axis("red", "Red", SemanticVector({"answer": 1.0})),
        Axis("blue", "Blue", SemanticVector({"answer": 1.0})),
        Axis("cue", "Cue", SemanticVector({"signal": 1.0}), cue_specificity),
        *(Axis(name, name, SemanticVector({})) for name in _SYMBOLS.ids),
    ]
    concepts = {
        name: Concept(name, SemanticVector({name: 1.0}))
        for name in ("red", "blue", "cue", "other", *_SYMBOLS.ids)
    }
    return Predictor(
        SemanticSpace(axes), concepts, patterns,
        ("red", "blue", "cue", "other", "@end"), _SYMBOLS,
        CompositionProjection(), policy,
    )


def _pattern(
    before: str, after: str, *, depth: int = 1, weight: float = 0.9,
) -> TemporalPattern:
    return TemporalPattern(
        f"{before}-{after}", depth,
        SemanticVector({before: 1.0}), SemanticVector({after: 1.0}),
        1, 2, weight,
    )


def test_unobserved_lexical_concepts_are_candidates() -> None:
    predictor = _predictor(_pattern("signal", "answer"))
    result = predictor.predict((certain("cue"),))

    assert {candidate.concept_id for candidate in result.candidates} == {"red", "blue"}
    assert result.selected is None
    assert all(candidate.pattern_score == pytest.approx(0.9) for candidate in result.candidates)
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
    assert any(set(group.members) == {"red", "blue"} for group in result.levels[0].retained)
    assert {candidate.concept_id for candidate in result.candidates} == {"red", "blue"}
    assert result.levels[0].retained[0].fine_score == pytest.approx(0.9)


def test_retrieval_limit_and_prior_are_respected() -> None:
    predictor = _predictor(
        _pattern("signal", "answer"),
        policy=replace(InferencePolicy(), retrieval_limit=1),
    )
    result = predictor.predict(((LexicalSense("cue", 0.5), LexicalSense("other", 0.5)),))

    assert result.retrieved == 1
    assert result.selected is not None
    assert result.selected.pattern_score == pytest.approx(0.45)


def test_pattern_distance_is_a_data_parameter() -> None:
    with pytest.raises(ValueError, match="Invalid temporal distance"):
        replace(_pattern("signal", "answer"), min_distance=3)
    predictor = _predictor(_pattern("signal", "answer"))
    assert predictor.predict((certain("cue"), (), ()), position=3).selected is None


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
        _Cluster((i,), (_Possibility(SemanticVector({word: 1}), 1, 1, ((i, word),)),))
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
                option = _Possibility(SemanticVector({"root": 1}), 1, 1, sources, children)
                parents.append(_Cluster(tuple(i for i, _ in sources), (option,), indices))
            levels.append(tuple(parents))
        result = predictor._evaluate(
            _Hierarchy(tuple(levels)), ("red", "blue"), len(words), set(range(len(words))), {}, _SequenceEvidence(),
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
            TemporalElement(SemanticVector({"cue": 1}), importance),
            TemporalElement(SemanticVector({"red": 1})),
            TemporalElement(SemanticVector({"blue": 1})),
        ),
        1, 2, 0.8,
    )


@pytest.mark.parametrize("position", [0, 1, 2])
def test_sequence_scores_any_missing_position(position: int) -> None:
    words = ("cue", "red", "blue")
    context = tuple(certain(word) if i != position else () for i, word in enumerate(words))
    result = _predictor(_sequence()).predict(context, position)
    assert result.selected is not None
    assert result.selected.concept_id == words[position]
    assert result.selected.pattern_score == pytest.approx(0.8)
    assert result.selected.evidence == "sequence"


def test_importance_discounts_uncertainty_only_within_its_pattern() -> None:
    context = ((LexicalSense("cue", 0.25), LexicalSense("other", 0.75)), (), certain("red"))
    result = _predictor(_sequence(0.5)).predict(context)
    assert result.candidates[0].pattern_score == pytest.approx(0.4)
    assert _predictor(_sequence()).predict(context).candidates[0].pattern_score == pytest.approx(0.2)
    assert not _predictor(_sequence()).predict((certain("cue"), (), (), certain("red"))).candidates
    assert not _predictor(_sequence()).predict((certain("red"), certain("cue"))).candidates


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
    assert not predictor.predict((ambiguous, certain("blue"))).element_matches


@pytest.mark.parametrize("specificity", [0.1, 0.5, 1.0])
def test_specificity_scales_final_context_gain_even_for_exact_repetition(specificity: float) -> None:
    policy = InferencePolicy(distance_decay=1.0, grounding_weight=1.0, feedback_iterations=0)
    predictor = _predictor(
        _pattern("signal", "answer", weight=0.5), policy=policy, cue_specificity=specificity,
    )
    result = predictor.predict(tuple(certain(word) for word in ("cue", "red", "@input", "cue")))
    red = next(item for item in result.candidates if item.concept_id == "red")
    assert red.context_support == pytest.approx(specificity)
    assert red.score == pytest.approx(0.5 + 0.25 * specificity)
