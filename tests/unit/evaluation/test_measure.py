import pytest
from evals.measure import measure, ranking
from slang_language import load_knowledge


def test_rank_keeps_ties_unanswered_mass_and_missing_targets_distinct():
    scores = {"left": 0.4, "right": 0.4, None: 0.2}
    tied = ranking(scores, "left")
    assert tied["rank"] == 1 and tied["tied"] and tied["margin"] == 0
    assert tied["candidate_count"] == 3
    missing = ranking(scores, "other")
    assert missing["rank"] is None and missing["weight"] == 0
    assert missing["margin"] == -0.4
    assert ranking({None: 0.8, "left": 0.2}, "left")["rank"] == 2


def test_generation_only_counts_correct_inference_and_never_conditions_memory(
    minimal_world_directory,
):
    cases = [
        {
            "id": "one",
            "turns": [
                {"text": "ball where?", "answer_concept": "a"},
                {"text": "ball move to a", "expect": "accept"},
                {"text": "ball where?", "answer_concept": "a"},
                {"text": "ball where?", "answer_concept": "a"},
            ],
        }
    ]
    inference, generation = measure(
        load_knowledge((minimal_world_directory / "knowledge.json")),
        cases,
        {("one", 1): "a", ("one", 3): "ball at a", ("one", 4): "a"},
    )
    assert inference["summary"]["answer"] == {"matched": 2, "total": 3}
    assert generation["summary"] == {"references": 3, "evaluated": 2, "exact": 1}
    assert [r["exact"] for r in generation["records"]] == [None, False, True]


def test_context_deltas_compare_fresh_sessions_without_grading_the_probe(
    minimal_world_directory,
):
    cases = [
        {
            "id": "changed",
            "turns": [
                {"text": "ball move to a", "expect": "accept"},
                {"text": "ball where?", "probe": "a", "baseline": "empty"},
            ],
        },
        {"id": "empty", "turns": [{"text": "ball where?", "probe": "a"}]},
    ]
    inference, _ = measure(
        load_knowledge((minimal_world_directory / "knowledge.json")), cases, {}
    )
    probe = inference["records"][1]
    assert 0 < probe["weight_delta"] == probe["weight"] < 1
    assert "matched" not in inference["records"][1]
    assert inference["summary"]["ranking"]["targets"] == 0


def test_generation_rejects_orphan_references(minimal_world_directory):
    cases = [{"id": "one", "turns": [{"text": "ball where?", "expect": "unknown"}]}]
    with pytest.raises(ValueError, match="unmatched"):
        measure(
            load_knowledge((minimal_world_directory / "knowledge.json")),
            cases,
            {("one", 1): "a"},
        )
