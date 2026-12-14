from dataclasses import replace

import pytest

from slang.inference import (
    CompositionRelation,
    CompositionRule,
    CompositionSlot,
    LodSearchPolicy,
    MultiscaleSearchPolicy,
    ScoringPolicy,
    infer,
    infer_multiscale,
)
from slang.language import LexicalSense, Lexicon
from slang.semantics import (
    Axis,
    BackgroundEntry,
    BackgroundIndex,
    Concept,
    SemanticSpace,
    SemanticVector,
)


def _coupled_problem(count: int):
    space = SemanticSpace([
        Axis("kind", "Kind", SemanticVector({})),
        Axis("family", "Family", SemanticVector({})),
        Axis("band", "Band", SemanticVector({"family": 1.0})),
        Axis("feature", "Feature", SemanticVector({"band": 1.0})),
    ])
    concepts = {
        f"c{i}": Concept(f"c{i}", SemanticVector({"kind": 1.0, "feature": value}))
        for i, value in enumerate((0.1, 0.2, 0.8, 0.9))
    }
    words = tuple(f"w{i}" for i in range(count))
    lexicon = Lexicon({
        word: tuple(
            LexicalSense(concept, prior)
            for concept, prior in zip(
                concepts, (0.1, 0.2, 0.6, 0.1), strict=True
            )
        )
        for word in words
    })
    rule = CompositionRule(
        "coupled",
        "combine",
        tuple(
            CompositionSlot(SemanticVector({"kind": 1.0, "feature": 0.8}), role=word)
            for word in words
        ),
        tuple(
            CompositionRelation(left, right, ("feature",), weight=4.0)
            for left, right in zip(words, words[1:])
        ),
    )
    return words, lexicon, concepts, space, (rule,), ScoringPolicy()


def test_wide_search_matches_reference_including_nonlocal_relation() -> None:
    words, lexicon, concepts, space, rules, scoring = _coupled_problem(4)
    rule = replace(
        rules[0],
        relations=(
            *rules[0].relations,
            CompositionRelation(words[0], words[-1], ("feature",), weight=5.0),
        ),
    )
    args = words, lexicon, concepts, space, (rule,), scoring
    reference = infer(*args)
    result = infer_multiscale(
        *args,
        policy=MultiscaleSearchPolicy(
            LodSearchPolicy(levels=2, bins=2, beam_width=256),
            background_weight=0.0,
        ),
    )

    assert reference.selected is not None and result.selected is not None
    assert result.selected.expression == reference.selected.expression
    assert result.selected.score == reference.selected.score
    assert result.selected.vector is not None
    assert len(result.candidates) == len(reference.candidates)
    assert {c.senses: c.score for c in result.candidates} == {
        c.senses: c.score for c in reference.candidates
        if c.score.compatible
    }
    assert not result.pruned
    assert [level.depth for level in result.multiscale_levels] == [2, 1, 0]


@pytest.mark.parametrize("count", [8, 16, 32])
def test_local_pair_work_is_bounded_by_span_count(count: int) -> None:
    result = infer_multiscale(
        *_coupled_problem(count),
        policy=MultiscaleSearchPolicy(
            LodSearchPolicy(levels=2, bins=2, beam_width=2),
            background_weight=0.0,
        ),
    )

    assert result.reference_candidate_count == 4**count
    assert result.selected is not None
    assert result.selected.senses == ("c2",) * count
    assert len(result.multiscale_levels) == 3
    assert all(len(level.spans) == 2 * count - 1 for level in result.multiscale_levels)
    # At most four lexical groups and two retained groups per internal span.
    assert result.evaluated_combinations <= 3 * (count - 1) * 4**2


def test_temporal_hierarchy_merges_closest_adjacent_spans_first() -> None:
    space = SemanticSpace([Axis("value", "Value", SemanticVector({}))])
    concepts = {
        word: Concept(word, SemanticVector({"value": value}))
        for word, value in zip("abcd", (0.1, 0.9, 0.91, 0.2), strict=True)
    }
    lexicon = Lexicon({word: (LexicalSense(word, 1.0),) for word in concepts})
    rule = CompositionRule(
        "sequence",
        "sequence",
        tuple(CompositionSlot(concept.vector, role=word) for word, concept in concepts.items()),
    )
    result = infer_multiscale(
        tuple("abcd"), lexicon, concepts, space, (rule,), ScoringPolicy()
    )

    assert result.selected is not None
    first_merge = result.multiscale_levels[0].spans[4]
    assert (first_merge.start, first_merge.stop, first_merge.children) == (1, 3, (1, 2))


def test_background_context_refines_ambiguous_leaf_and_receives_feedback() -> None:
    space = SemanticSpace([
        Axis(axis, axis, SemanticVector({})) for axis in ("kind", "color", "cue")
    ])
    concepts = {
        "cold": Concept("cold", SemanticVector({"kind": 1.0, "color": 0.0})),
        "hot": Concept("hot", SemanticVector({"kind": 1.0, "color": 1.0})),
        "cue": Concept("cue", SemanticVector({"cue": 1.0})),
    }
    lexicon = Lexicon({
        "word": (LexicalSense("cold", 0.55), LexicalSense("hot", 0.45)),
        "cue": (LexicalSense("cue", 1.0),),
    })
    rule = CompositionRule(
        "pair",
        "pair",
        (
            CompositionSlot(SemanticVector({"kind": 1.0}), role="value"),
            CompositionSlot(SemanticVector({"cue": 1.0}), role="cue"),
        ),
    )
    background = BackgroundIndex((
        BackgroundEntry("context", SemanticVector({"color": 1.0, "cue": 1.0}), 2),
    ))
    args = ("word", "cue"), lexicon, concepts, space, (rule,), ScoringPolicy()
    without = infer(*args)
    result = infer_multiscale(
        *args,
        policy=MultiscaleSearchPolicy(
            LodSearchPolicy(levels=1, bins=2, beam_width=1), background_weight=3.0
        ),
        background=(background,),
    )

    assert without.selected is not None and without.selected.senses[0] == "cold"
    assert result.selected is not None and result.selected.senses[0] == "hot"
    coarse, fine = result.multiscale_levels
    leaf = {group.senses[0]: group for group in coarse.spans[0].groups}
    assert leaf["cold"].outside_score is None
    assert leaf["hot"].outside_score is not None
    assert leaf["hot"].fine_score == result.selected.score.total
    assert coarse.spans[-1].groups[0].background_id == "context"
    assert fine.spans[0].evaluated == 1
    assert result.selected.score.background_bonus > 0


def test_failed_fine_refinement_reopens_a_wider_frontier() -> None:
    space = SemanticSpace([
        Axis("group", "Group", SemanticVector({})),
        Axis("wanted", "Wanted", SemanticVector({"group": 1.0})),
        Axis("other", "Other", SemanticVector({"group": 1.0})),
        Axis("cue", "Cue", SemanticVector({})),
    ])
    concepts = {
        "good": Concept("good", SemanticVector({"wanted": 1.0})),
        "bad": Concept("bad", SemanticVector({"wanted": 0.0, "other": 0.6})),
        "cue": Concept("cue", SemanticVector({"cue": 1.0})),
    }
    lexicon = Lexicon({
        "word": (LexicalSense("bad", 0.9), LexicalSense("good", 0.1)),
        "cue": (LexicalSense("cue", 1.0),),
    })
    rule = CompositionRule(
        "pair",
        "pair",
        (
            CompositionSlot(SemanticVector({"wanted": 1.0}), role="value"),
            CompositionSlot(SemanticVector({"cue": 1.0}), role="cue"),
        ),
    )
    result = infer_multiscale(
        ("word", "cue"), lexicon, concepts, space, (rule,), ScoringPolicy(),
        policy=MultiscaleSearchPolicy(LodSearchPolicy(levels=1, bins=4, beam_width=1)),
    )

    assert result.selected is not None
    assert result.selected.senses == ("good", "cue")
    assert {level.attempt for level in result.multiscale_levels} == {1, 2}
    assert result.multiscale_levels[0].spans[-1].groups[0].senses == ("bad", "cue")
