"""Evaluate exact outputs, resolved values and knowledge changes."""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NotRequired, TypedDict, cast

from slang_core.inference import EvaluationBudget
from slang_core.memory import Patch
from slang_language import Engine, Knowledge


def changes(patch: Patch):
    return [
        (key, sorted(value, key=repr) if isinstance(value, frozenset) else value)
        for key, value in sorted(patch, key=lambda item: repr(item[0]))
    ]


class Turn(TypedDict):
    text: str
    output: str | None
    answer_concept: NotRequired[str]


class Case(TypedDict):
    id: str
    tags: NotRequired[list[str]]
    turns: list[Turn]


def load_cases(directory: Path, split: str) -> tuple[Case, ...]:
    root = directory / (
        "evaluation/legacy/language/en"
        if (directory / "evaluation").exists()
        else "cases"
    )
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
    knowledge: Knowledge,
    cases: Sequence[Case],
    *,
    budget=EvaluationBudget(),
) -> dict[str, object]:
    if not cases or any(not case["turns"] for case in cases):
        raise ValueError("Evaluation requires nonempty cases and turns")
    counts: Counter[str] = Counter()
    terminations: Counter[str] = Counter()
    times: list[float] = []
    failures = []
    tags: dict[str, Counter[str]] = {}
    unknown = knowledge.lexicon.realize(knowledge.unknown_response)
    started = perf_counter()
    engine = Engine(knowledge)
    setup_ms = (perf_counter() - started) * 1000.0

    for case in cases:
        engine = Engine(knowledge)
        case_ok = True
        for index, turn in enumerate(case["turns"]):
            start = perf_counter()
            result = engine.interact(turn["text"], budget=budget)
            times.append((perf_counter() - start) * 1000.0)
            expected = turn["output"]
            correct = result.output == expected
            case_ok = case_ok and correct
            category = (
                "silent"
                if expected is None
                else "unknown"
                if expected == unknown
                else "answer"
            )
            _record(counts, category, correct)
            execution = result.execution
            if execution:
                counts["interpretations"] += len(execution.readings)
                counts["committed_attributes"] += len(execution.committed)
                counts["unresolved_turns"] += int(execution.unresolved)
            terminations[result.termination] += 1
            for tag in case.get("tags", []):
                _record(tags.setdefault(tag, Counter()), category, correct)

            answer_concept = turn.get("answer_concept")
            value_correct = None
            if answer_concept is not None:
                if answer_concept not in knowledge.concepts or category != "answer":
                    raise ValueError(
                        f"Invalid answer concept in {case['id']}: {answer_concept}"
                    )
                value_correct = result.termination == "end" and (
                    result.concepts == (answer_concept,)
                    or (correct and answer_concept in result.concepts)
                )
                counts.update(value_turns=1, value_correct=int(value_correct))
                for tag in case.get("tags", []):
                    tags[tag].update(value_turns=1, value_correct=int(value_correct))

            if not correct or value_correct is False:
                failures.append(
                    {
                        "case": case["id"],
                        "turn": index + 1,
                        "input": turn["text"],
                        "expected_output": expected,
                        "actual_output": result.output,
                        "termination": result.termination,
                        "answer_concept": answer_concept,
                        "actual_concepts": result.concepts,
                        "value_correct": value_correct,
                        "changes": changes(execution.committed) if execution else [],
                    }
                )
        counts["cases_correct"] += int(case_ok)
        for tag in case.get("tags", []):
            tags[tag].update(cases=1, cases_correct=int(case_ok))

    return {
        "cases": len(cases),
        **dict(counts),
        "output_accuracy": counts["correct"] / counts["turns"],
        "case_accuracy": counts["cases_correct"] / len(cases),
        "value_accuracy": (
            counts["value_correct"] / counts["value_turns"]
            if counts["value_turns"]
            else None
        ),
        "setup_ms": setup_ms,
        **_latency(times),
        "terminations": dict(terminations),
        "by_tag": dict(sorted(tags.items())),
        "failures": failures,
    }
