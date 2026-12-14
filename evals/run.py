"""Run independently labeled dialogue cases against the available search modes."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NotRequired, TypedDict, cast

from slang import Engine, Knowledge, load_knowledge
from slang.inference import InferenceResult, LodSearchPolicy, MultiscaleSearchPolicy
from slang.semantics import SemanticExpression


class _ExpressionData(TypedDict):
    predicate: str
    arguments: dict[str, str]


class _Turn(TypedDict):
    text: str
    expression: _ExpressionData | None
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


def _expression_data(expression: SemanticExpression | None) -> _ExpressionData | None:
    if expression is None:
        return None
    return {"predicate": expression.predicate, "arguments": dict(expression.arguments)}


def _matches(
    expression: SemanticExpression | None, expected: _ExpressionData | None
) -> bool:
    return _expression_data(expression) == expected


def _gold_survival(
    result: InferenceResult, expected: _ExpressionData, knowledge: Knowledge
) -> dict[str, bool]:
    """Check labeled role bindings against retained derivation links."""
    rules = {rule.id: rule for rule in knowledge.compositions}
    survival: dict[str, bool] = {}
    for level in result.lod_levels:
        key = f"lod:{level.depth}"
        survival.setdefault(key, False)
        for item in level.retained:
            rule = rules[item.rule_id]
            if rule.predicate != expected["predicate"] or rule.roles != expected["arguments"].keys():
                continue
            if all(
                slot.role is None or expected["arguments"][slot.role] in members
                for slot, members in zip(rule.slots, item.members, strict=True)
            ):
                survival[key] = True
    for level in result.multiscale_levels:
        key = f"multiscale:{level.attempt}:{level.depth}"
        survival.setdefault(key, False)
        rule = rules[level.rule_id]
        if rule.predicate != expected["predicate"] or rule.roles != expected["arguments"].keys():
            continue
        supported: list[tuple[bool, ...]] = []
        for span in level.spans:
            if not span.children:
                role = rule.slots[span.start].role
                supported.append(tuple(
                    any(
                        role is None or senses[0] == expected["arguments"][role]
                        for senses in group.member_senses
                    )
                    for group in span.groups
                ))
            else:
                left, right = span.children
                supported.append(tuple(
                    any(
                        supported[left][i] and supported[right][j]
                        for i, j in group.child_groups
                    )
                    for group in span.groups
                ))
        if supported and any(supported[-1]):
            survival[key] = True
    return survival


def _evaluate(
    knowledge: Knowledge,
    cases: tuple[_Case, ...],
    search: str,
    policy: LodSearchPolicy,
    background_weight: float,
) -> dict[str, object]:
    counts: Counter[str] = Counter()
    times: list[float] = []
    failures = []
    tags: dict[str, Counter[str]] = {}
    survival_counts: dict[str, Counter[str]] = {}
    for case in cases:
        engine = Engine(
            knowledge,
            lod=policy if search == "lod" else None,
            multiscale=(
                MultiscaleSearchPolicy(policy, background_weight=background_weight)
                if search == "multiscale" else None
            ),
        )
        for index, turn in enumerate(case["turns"]):
            start = perf_counter()
            result = engine.interact(turn["text"])
            times.append((perf_counter() - start) * 1000.0)
            selected = result.inference.selected
            actual = selected.expression if selected else None
            expected = turn["expression"]
            expression_ok = _matches(actual, expected)
            output_ok = result.output == turn["output"]
            counts.update(turns=1, expressions_correct=expression_ok, outputs_correct=output_ok)
            counts["both_correct"] += expression_ok and output_ok
            counts["reference_assignments"] += result.inference.reference_candidate_count
            counts["evaluated_combinations"] += result.inference.evaluated_combinations
            counts["pruned_turns"] += result.inference.pruned
            if expected is not None:
                counts["positive_turns"] += 1
                counts["gold_candidate_present"] += any(
                    candidate.score.compatible and _matches(candidate.expression, expected)
                    for candidate in result.inference.candidates
                )
                for key, survives in _gold_survival(result.inference, expected, knowledge).items():
                    survival_counts.setdefault(key, Counter()).update(
                        total=1, survived=survives
                    )
            else:
                counts["rejection_turns"] += 1
                counts["rejections_correct"] += actual is None
            for tag in case.get("tags", []):
                tags.setdefault(tag, Counter()).update(
                    turns=1, correct=expression_ok and output_ok
                )
            if not expression_ok or not output_ok:
                failures.append({
                    "case": case["id"],
                    "turn": index + 1,
                    "input": turn["text"],
                    "expected_expression": expected,
                    "actual_expression": _expression_data(actual),
                    "expected_output": turn["output"],
                    "actual_output": result.output,
                })
    times.sort()
    return {
        "search": search,
        "cases": len(cases),
        **dict(counts),
        "expression_accuracy": counts["expressions_correct"] / counts["turns"],
        "output_accuracy": counts["outputs_correct"] / counts["turns"],
        "joint_accuracy": counts["both_correct"] / counts["turns"],
        "p50_ms": median(times),
        "p95_ms": times[min(len(times) - 1, (95 * len(times) - 1) // 100)],
        "work_unit": "local pairs" if search == "multiscale" else "combinations",
        "by_tag": dict(sorted(tags.items())),
        "gold_survival": dict(sorted(survival_counts.items())),
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=Path("datasets/spatial-world"))
    parser.add_argument("--search", choices=("all", "exhaustive", "lod", "multiscale"), default="all")
    parser.add_argument("--split", choices=("all", "development", "challenge"), default="all")
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--bins", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--background-weight", type=float, default=0.0)
    args = parser.parse_args()

    knowledge = load_knowledge(args.dataset)
    cases = _load_cases(args.dataset, args.split)
    policy = LodSearchPolicy(args.levels, args.bins, args.beam_width)
    searches = ("exhaustive", "lod", "multiscale") if args.search == "all" else (args.search,)
    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "vocabulary": len(knowledge.lexicon.entries),
        "concepts": len(knowledge.concepts),
        "axes": len(knowledge.space.axes),
        "background_weight": args.background_weight,
        "results": [
            _evaluate(knowledge, cases, search, policy, args.background_weight)
            for search in searches
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
