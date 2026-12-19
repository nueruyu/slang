"""Shared exact-output evaluation and first-prediction diagnostics."""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NotRequired, TypedDict, cast

from slang import Engine, Knowledge, TurnResult
from slang.inference import InferencePolicy
from slang.memory import Memory


class Turn(TypedDict):
    text: str
    output: str | None
    answer_concept: NotRequired[str]


class Case(TypedDict):
    id: str
    tags: NotRequired[list[str]]
    turns: list[Turn]


def load_cases(directory: Path, split: str) -> tuple[Case, ...]:
    root = directory / "cases"
    if split != "all":
        root = root / split
    cases: list[Case] = []
    identifiers: set[str] = set()
    for path in sorted(root.rglob("*.json")):
        entries = cast(list[Case], json.loads(path.read_text(encoding="utf-8")))
        for case in entries:
            if case["id"] in identifiers or not case["turns"]:
                raise ValueError(f"Duplicate or empty case: {case['id']}")
            identifiers.add(case["id"])
            cases.append(case)
    if not cases:
        raise ValueError(f"No evaluation cases in {root}")
    return tuple(cases)


def _gold_diagnostic(
    result: TurnResult, expected: str, knowledge: Knowledge, answer_concept: str | None = None,
) -> dict[str, object]:
    # A single-word answer has a well-defined set of lexical concept candidates.
    # Longer outputs retain the exact-string metric but are not treated as a
    # one-step semantic prediction.
    gold = (
        {answer_concept} if answer_concept is not None
        else {sense.concept_id for sense in knowledge.lexicon.lookup(expected)}
    )
    first = result.predictions[0] if result.predictions else None
    if result.execution is not None:
        return {"status": "resolved" if result.execution.answer in gold else "unresolved",
                "retained": {}, "selected": result.execution.answer}
    if not gold or first is None:
        return {"status": "no_prediction", "retained": {}}

    retained = {
        str(level.depth): any(gold.intersection(group.members) for group in level.retained)
        for level in first.levels
    }
    candidates = first.candidates
    matches = [item for item in candidates if item.concept_id in gold]
    gold_score = max((item.score for item in matches), default=None)
    selected = first.selected
    if selected is not None and selected.concept_id in gold:
        status = "selected"
    elif matches:
        status = "ranked_not_selected"
    elif not any(retained.values()):
        status = "absent_at_coarse_frontier"
    elif retained and not tuple(retained.values())[-1]:
        status = "lost_in_refinement"
    else:
        status = "retained_without_positive_score"

    return {
        "status": status,
        "retained": retained,
        "gold_score": gold_score,
        "gold_rank": (
            1 + sum(item.score > gold_score for item in candidates)
            if gold_score is not None else None
        ),
        "selected": selected.concept_id if selected else None,
        "top_candidates": [
            {
                "concept": item.concept_id,
                "score": item.score,
                "pattern_score": item.pattern_score,
                "context_support": item.context_support,
                "evidence": item.evidence,
            }
            for item in candidates[:3]
        ],
    }


def _record(counts: Counter[str], category: str, correct: bool) -> None:
    counts.update(turns=1, correct=int(correct))
    counts[f"{category}_turns"] += 1
    counts[f"{category}_correct"] += int(correct)


def _latency(times: Sequence[float]) -> dict[str, float]:
    ordered = sorted(times)
    return {
        "p50_ms": median(ordered),
        "p95_ms": ordered[min(len(ordered) - 1, (95 * len(ordered) - 1) // 100)],
    }


def evaluate(
    knowledge: Knowledge, cases: Sequence[Case], policy: InferencePolicy,
) -> dict[str, object]:
    if not cases or any(not case["turns"] for case in cases):
        raise ValueError("Evaluation requires nonempty cases and turns")
    counts: Counter[str] = Counter()
    terminations: Counter[str] = Counter()
    times: list[float] = []
    failures = []
    tags: dict[str, Counter[str]] = {}
    diagnostics: Counter[str] = Counter()
    survival: dict[str, Counter[str]] = {}
    unknown = knowledge.lexicon.realize(knowledge.unknown_response)
    started = perf_counter()
    engine = Engine(knowledge, policy=policy)
    setup_ms = (perf_counter() - started) * 1000.0

    for case in cases:
        engine.memory = Memory()
        case_ok = True
        for index, turn in enumerate(case["turns"]):
            start = perf_counter()
            result = engine.interact(turn["text"])
            times.append((perf_counter() - start) * 1000.0)
            expected = turn["output"]
            correct = result.output == expected
            case_ok = case_ok and correct
            category = (
                "silent" if expected is None else "unknown" if expected == unknown else "answer"
            )
            _record(counts, category, correct)
            counts["predictions"] += len(result.predictions)
            counts["retrieved_candidates"] += sum(p.retrieved for p in result.predictions)
            counts["evaluated_groups"] += sum(p.evaluated_groups for p in result.predictions)
            counts["refinement_passes"] += sum(len(p.refinements) for p in result.predictions)
            for prediction in result.predictions:
                for refinement in prediction.refinements:
                    counts["proposed_merges"] += refinement.proposed_merges
                    counts["selected_merges"] += len(refinement.merges)
                    counts["option_updates"] += refinement.option_updates
                if prediction.refinements:
                    initial = prediction.refinements[0].best_score
                    chosen = prediction.refinements[prediction.selected_iteration]
                    counts["improved_best_scores"] += int(chosen.best_score > initial)
            counts["selected_refinements"] += sum(p.selected_iteration > 0 for p in result.predictions)
            counts["changed_layouts"] += sum(
                len({item.temporal_clusters for item in p.refinements}) > 1
                for p in result.predictions
            )
            terminations[result.termination] += 1
            for tag in case.get("tags", []):
                _record(tags.setdefault(tag, Counter()), category, correct)

            answer_concept = turn.get("answer_concept")
            value_correct = None
            if answer_concept is not None:
                if answer_concept not in knowledge.concepts or category != "answer":
                    raise ValueError(f"Invalid answer concept in {case['id']}: {answer_concept}")
                value_correct = (
                    result.termination == "end"
                    and (
                        result.concepts == (answer_concept,)
                        or (correct and answer_concept in result.concepts)
                    )
                )
                counts.update(value_turns=1, value_correct=int(value_correct))
                for tag in case.get("tags", []):
                    tags[tag].update(value_turns=1, value_correct=int(value_correct))

            diagnostic = None
            if category == "answer" and expected is not None and (
                answer_concept is not None or knowledge.lexicon.lookup(expected)
            ):
                diagnostic = _gold_diagnostic(result, expected, knowledge, answer_concept)
                diagnostics[str(diagnostic["status"])] += 1
                for depth, present in cast(dict[str, bool], diagnostic["retained"]).items():
                    survival.setdefault(depth, Counter()).update(total=1, retained=int(present))
                if diagnostic["status"] == "selected" and not correct:
                    diagnostics["selected_but_wrong_output"] += 1

            if not correct or value_correct is False:
                failures.append({
                    "case": case["id"],
                    "turn": index + 1,
                    "input": turn["text"],
                    "expected_output": expected,
                    "actual_output": result.output,
                    "termination": result.termination,
                    "answer_concept": answer_concept,
                    "actual_concepts": result.concepts,
                    "value_correct": value_correct,
                    "first_prediction": diagnostic,
                })
        counts["cases_correct"] += int(case_ok)
        for tag in case.get("tags", []):
            tags[tag].update(cases=1, cases_correct=int(case_ok))

    return {
        "cases": len(cases),
        **dict(counts),
        "output_accuracy": counts["correct"] / counts["turns"],
        "case_accuracy": counts["cases_correct"] / len(cases),
        "value_accuracy": (
            counts["value_correct"] / counts["value_turns"] if counts["value_turns"] else None
        ),
        "setup_ms": setup_ms,
        **_latency(times),
        "terminations": dict(terminations),
        "by_tag": dict(sorted(tags.items())),
        "first_prediction": dict(diagnostics),
        "gold_survival": dict(sorted(survival.items(), key=lambda item: -int(item[0]))),
        "failures": failures,
    }

