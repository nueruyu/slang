"""Evaluate generated output without using gold labels as knowledge."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NotRequired, TypedDict, cast

from slang import Engine, Knowledge, load_knowledge
from slang.inference import InferencePolicy
from slang.memory import Memory


class _Turn(TypedDict):
    text: str
    output: str | None


class _Case(TypedDict):
    id: str
    tags: NotRequired[list[str]]
    turns: list[_Turn]


def _load_cases(directory: Path, split: str) -> tuple[_Case, ...]:
    root = directory / "cases"
    if split != "all":
        root = root / split
    cases: list[_Case] = []
    identifiers: set[str] = set()
    for path in sorted(root.rglob("*.json")):
        entries = cast(list[_Case], json.loads(path.read_text(encoding="utf-8")))
        for case in entries:
            if case["id"] in identifiers or not case["turns"]:
                raise ValueError(f"Duplicate or empty case: {case['id']}")
            identifiers.add(case["id"])
            cases.append(case)
    if not cases:
        raise ValueError(f"No evaluation cases in {root}")
    return tuple(cases)


def _evaluate(
    knowledge: Knowledge, cases: tuple[_Case, ...], policy: InferencePolicy,
) -> dict[str, object]:
    counts: Counter[str] = Counter()
    terminations: Counter[str] = Counter()
    times: list[float] = []
    failures = []
    tags: dict[str, Counter[str]] = {}
    unknown = knowledge.lexicon.realize(knowledge.unknown_response)
    engine = Engine(knowledge, policy=policy)
    for case in cases:
        engine.memory = Memory()
        for index, turn in enumerate(case["turns"]):
            start = perf_counter()
            result = engine.interact(turn["text"])
            times.append((perf_counter() - start) * 1000.0)
            expected = turn["output"]
            correct = result.output == expected
            counts.update(turns=1, correct=correct)
            category = "silent" if expected is None else "unknown" if expected == unknown else "answer"
            counts[f"{category}_turns"] += 1
            counts[f"{category}_correct"] += correct
            counts["predictions"] += len(result.predictions)
            counts["retrieved_candidates"] += sum(p.retrieved for p in result.predictions)
            counts["evaluated_groups"] += sum(
                level.evaluated_groups for prediction in result.predictions
                for level in prediction.levels
            )
            terminations[result.termination] += 1
            for tag in case.get("tags", []):
                tags.setdefault(tag, Counter()).update(turns=1, correct=correct)
            if not correct:
                failures.append({
                    "case": case["id"],
                    "turn": index + 1,
                    "input": turn["text"],
                    "expected_output": expected,
                    "actual_output": result.output,
                    "termination": result.termination,
                })

    times.sort()
    return {
        "cases": len(cases),
        **dict(counts),
        "output_accuracy": counts["correct"] / counts["turns"],
        "p50_ms": median(times),
        "p95_ms": times[min(len(times) - 1, (95 * len(times) - 1) // 100)],
        "terminations": dict(terminations),
        "by_tag": dict(sorted(tags.items())),
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=Path("datasets/spatial-world"))
    parser.add_argument("--split", choices=("all", "development", "challenge"), default="all")
    parser.add_argument("--levels", type=int, default=InferencePolicy.semantic_levels)
    parser.add_argument("--beam-width", type=int, default=InferencePolicy.beam_width)
    parser.add_argument("--retrieval-limit", type=int, default=InferencePolicy.retrieval_limit)
    parser.add_argument("--window-size", type=int, default=InferencePolicy.window_size)
    args = parser.parse_args()

    knowledge = load_knowledge(args.dataset)
    directory = args.dataset if args.dataset.is_dir() else args.dataset.parent
    policy = InferencePolicy(
        semantic_levels=args.levels,
        beam_width=args.beam_width,
        retrieval_limit=args.retrieval_limit,
        window_size=args.window_size,
    )
    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "vocabulary": len(knowledge.lexicon.entries),
        "concepts": len(knowledge.concepts),
        "axes": len(knowledge.space.axes),
        "temporal_patterns": len(knowledge.temporal_patterns),
        "results": _evaluate(knowledge, _load_cases(directory, args.split), policy),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
