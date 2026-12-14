from dataclasses import replace

import pytest

from slang.inference import InferencePolicy, Predictor
from slang.language import LexicalSense
from slang.memory import DialogueSymbols, Observation, ObservationTurn, certain
from slang.semantics import (
    Axis,
    CompositionProjection,
    Concept,
    SemanticSpace,
    SemanticVector,
)

_SYMBOLS = DialogueSymbols("@input", "@output", "@end")


def _predictor(*observations: Observation, policy: InferencePolicy = InferencePolicy()) -> Predictor:
    axes = [
        Axis("root", "General", SemanticVector({})),
        Axis("kind", "Kind", SemanticVector({"root": 1.0})),
        *(
            Axis(name, name, SemanticVector({"kind": 1.0}))
            for name in ("cold", "hot", "cue", "extra", "ice", "fire")
        ),
        *(Axis(name, name, SemanticVector({})) for name in _SYMBOLS.ids),
    ]
    concepts = {
        name: Concept(name, SemanticVector({name: 1.0}))
        for name in ("cold", "hot", "cue", "extra", "ice", "fire", *_SYMBOLS.ids)
    }
    return Predictor(
        SemanticSpace(axes), concepts, observations, _SYMBOLS,
        CompositionProjection(), policy,
    )


def _observation(name: str, inputs: tuple[str, ...], output: str) -> Observation:
    return Observation(name, (ObservationTurn(inputs, (output,)),))


def _context(*concepts: str):
    return tuple(certain(concept) for concept in concepts)


def test_coarse_group_keeps_different_fine_continuations() -> None:
    predictor = _predictor(
        _observation("cold", ("cold", "cue"), "ice"),
        _observation("hot", ("hot", "cue"), "fire"),
        policy=replace(InferencePolicy(), beam_width=1),
    )

    result = predictor.predict(_context("@input", "hot", "cue", "@output"))

    assert result.selected is not None
    assert result.selected.concept_id == "fire"
    assert result.selected.score == pytest.approx(1.0)
    assert [level.depth for level in result.levels] == [2, 1, 0]
    assert len(result.levels[0].temporal_spans) == 1
    assert len(result.levels[-1].temporal_spans) == 4
    assert any(
        "cold:0:0" in group.evidence and "hot:0:0" in group.evidence
        for group in result.levels[0].retained
    )
    assert any(group.fine_similarity == pytest.approx(1.0) for group in result.levels[0].retained)


def test_variable_length_context_is_not_rejected() -> None:
    predictor = _predictor(_observation("cold", ("cold", "cue"), "ice"))

    result = predictor.predict(_context("@input", "extra", "cold", "cue", "@output"))

    assert result.selected is not None
    assert result.selected.concept_id == "ice"
    assert 0.55 < result.selected.score < 1.0


def test_ambiguous_lexical_candidates_are_not_resolved_by_a_rule() -> None:
    predictor = _predictor(
        _observation("cold", ("cold", "cue"), "ice"),
        _observation("hot", ("hot", "cue"), "fire"),
    )
    context = (
        certain("@input"),
        (LexicalSense("cold", 0.5), LexicalSense("hot", 0.5)),
        certain("cue"),
        certain("@output"),
    )
    result = predictor.predict(context)

    assert result.selected is None
    candidates = {item.concept_id: item.score for item in result.candidates}
    assert candidates["ice"] == pytest.approx(candidates["fire"])
    assert result.levels[-1].possibility_counts[1] == 2


def test_previous_turns_supply_context_without_fact_operations() -> None:
    predictor = _predictor(
        Observation("cold", (
            ObservationTurn(("cold",), ()),
            ObservationTurn(("cue",), ("ice",)),
        )),
        Observation("hot", (
            ObservationTurn(("hot",), ()),
            ObservationTurn(("cue",), ("fire",)),
        )),
    )
    result = predictor.predict(_context(
        "@input", "hot", "@output", "@end", "@input", "cue", "@output"
    ))

    assert result.selected is not None
    assert result.selected.concept_id == "fire"
    assert result.selected.evidence == "hot:1:0"


def test_retrieval_is_bounded() -> None:
    predictor = _predictor(
        *(_observation(str(i), ("cold", "cue"), "ice") for i in range(12)),
        policy=replace(InferencePolicy(), retrieval_limit=3),
    )
    result = predictor.predict(_context("@input", "cold", "cue", "@output"))

    assert result.retrieved == 3
    assert all(level.evaluated_groups <= 3 for level in result.levels)
