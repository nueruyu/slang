from dataclasses import replace

import pytest

from slang.inference import (
    CompositionRelation,
    CompositionRule,
    CompositionSlot,
    LodSearchPolicy,
    ScoringPolicy,
    infer,
)
from slang.language import LexicalSense, Lexicon
from slang.semantics import Axis, Concept, SemanticSpace, SemanticVector


@pytest.fixture
def coupled_problem():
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
    lexicon = Lexicon({
        word: tuple(
            LexicalSense(concept, prior)
            for concept, prior in zip(concepts, priors, strict=True)
        )
        for word, priors in {
            "x": (0.3, 0.1, 0.5, 0.1),
            "y": (0.5, 0.1, 0.3, 0.1),
            "z": (0.5, 0.1, 0.3, 0.1),
        }.items()
    })
    rule = CompositionRule(
        "coupled",
        "combine",
        (
            CompositionSlot(SemanticVector({"kind": 1.0, "feature": 0.8}), role="x"),
            CompositionSlot(SemanticVector({"kind": 1.0}), role="y"),
            CompositionSlot(SemanticVector({"kind": 1.0}), role="z"),
        ),
        (
            CompositionRelation("x", "y", ("feature",), weight=4.0),
            CompositionRelation("y", "z", ("feature",), weight=4.0),
        ),
    )
    return lexicon, concepts, space, rule


def test_group_search_solves_coupled_combinations(coupled_problem) -> None:
    lexicon, concepts, space, rule = coupled_problem
    words = ("x", "y", "z")
    policy = ScoringPolicy()

    independent = infer(
        words, lexicon, concepts, space, (replace(rule, relations=()),), policy
    )
    exhaustive = infer(words, lexicon, concepts, space, (rule,), policy)
    lod = infer(
        words, lexicon, concepts, space, (rule,), policy,
        lod=LodSearchPolicy(levels=2, bins=2, beam_width=1),
    )

    assert independent.selected is not None
    assert independent.selected.senses == ("c2", "c0", "c0")
    assert exhaustive.selected is not None
    assert exhaustive.selected.senses == ("c2", "c2", "c2")
    assert lod.selected == exhaustive.selected
    assert lod.reference_candidate_count == len(exhaustive.candidates) == 64
    assert [level.evaluated for level in lod.lod_levels] == [8, 1]
    assert len(lod.candidates) == 8
    assert lod.evaluated_combinations == 17
    assert lod.pruned
    assert lod.lod_levels[0].retained[0].members == (("c2", "c3"),) * 3
    assert lod.lod_levels[0].retained[0].score.relations


def test_retaining_all_regions_matches_exhaustive(coupled_problem) -> None:
    lexicon, concepts, space, rule = coupled_problem
    args = (("x", "y", "z"), lexicon, concepts, space, (rule,), ScoringPolicy())
    exhaustive = infer(*args)
    lod = infer(*args, lod=LodSearchPolicy(levels=2, bins=2, beam_width=64))

    assert not lod.pruned
    assert lod.selected == exhaustive.selected
    assert len(lod.candidates) == len(exhaustive.candidates)
    assert {c.senses: c.score for c in lod.candidates} == {
        c.senses: c.score for c in exhaustive.candidates
    }


def test_coarse_ranking_can_discard_the_fine_winner() -> None:
    space = SemanticSpace([
        Axis("group", "Group", SemanticVector({})),
        Axis("wanted", "Wanted", SemanticVector({"group": 1.0})),
        Axis("other", "Other", SemanticVector({"group": 1.0})),
    ])
    concepts = {
        "fine": Concept("fine", SemanticVector({"wanted": 0.0, "other": 1.0})),
        "coarse": Concept("coarse", SemanticVector({"wanted": 0.3, "other": 0.0})),
    }
    lexicon = Lexicon({"word": (LexicalSense("fine", 0.5), LexicalSense("coarse", 0.5))})
    rule = CompositionRule(
        "test", "test", (CompositionSlot(SemanticVector({"wanted": 0.0}), role="x"),)
    )
    args = (
        ("word",), lexicon, concepts, space, (rule,),
        ScoringPolicy(coarse_weight=0.0),
    )
    exhaustive = infer(*args)
    lod = infer(*args, lod=LodSearchPolicy(levels=1, bins=2, beam_width=1))

    assert exhaustive.selected is not None
    assert exhaustive.selected.senses == ("fine",)
    assert lod.selected is not None
    assert lod.selected.senses == ("coarse",)
    assert lod.pruned


def test_unknown_and_zero_stay_in_different_groups() -> None:
    space = SemanticSpace([Axis("axis", "Axis", SemanticVector({}))])
    concepts = {
        "zero": Concept("zero", SemanticVector({"axis": 0.0})),
        "missing": Concept("missing", SemanticVector({})),
    }
    lexicon = Lexicon({"word": (LexicalSense("zero", 0.5), LexicalSense("missing", 0.5))})
    rule = CompositionRule(
        "test", "test", (CompositionSlot(SemanticVector({"axis": 0.0}), role="x"),)
    )
    result = infer(
        ("word",), lexicon, concepts, space, (rule,), ScoringPolicy(),
        lod=LodSearchPolicy(levels=1, beam_width=2),
    )

    assert result.lod_levels[0].evaluated == 2
    assert result.selected is not None
    assert result.selected.senses == ("zero",)
    assert not result.pruned
