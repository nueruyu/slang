"""Measure interpretation and conditional text realization separately."""

import argparse
import json
import tracemalloc
from collections import Counter, defaultdict
from math import exp, fsum, isclose
from pathlib import Path
from time import perf_counter

from slang_core.inference import EvaluationBudget
from slang_core.memory import members
from slang_language import Engine, load_knowledge


def ranking(weights, target):
    """Rank distinct alternatives. Missing targets have no rank and zero mass."""
    weight = weights.get(target, 0.0)
    others = [v for k, v in weights.items() if k != target]
    return {
        "target": target,
        "tied": target in weights and any(isclose(v, weight) for v in others),
        "candidate_count": len(weights),
        "rank": 1 + sum(v > weight and not isclose(v, weight) for v in others)
        if target in weights
        else None,
        "weight": weight,
        "margin": weight - max(others, default=0.0),
    }


def _answer(result, target):
    execution = result.execution
    weights = defaultdict(float)
    if execution and execution.query:
        for candidate in execution.candidates:
            # A set of simultaneous values is one candidate, not several chances.
            weights[candidate.value] = max(weights[candidate.value], candidate.weight)
    resolved = bool(execution and execution.query and execution.answer == target)
    return {"kind": "answer", "matched": resolved, **ranking(weights, target)}


def _subjects(engine, turn):
    # Include committed writes as well as pending alternatives. Explicit
    # subject targets in this dataset are vocabulary IDs, not heap addresses.
    axis, value = turn["attribute"], turn["value"]
    keys = {(s, axis) for s in engine.knowledge.concepts}
    weights = defaultdict(float)
    for local, log_weight in engine.memory.worlds():
        for key in keys:
            if value in members(engine.memory.heap.read(*key, local)):
                weights[key[0]] = max(weights[key[0]], exp(log_weight))
    return ranking(weights, turn["subject"])


def _observation(result, expected):
    execution = result.execution
    if expected == "unknown":
        return bool(execution and execution.query and execution.answer is None)
    if expected == "reject":
        return result.termination in {"unknown_input", "abstained"} and not (
            execution and (execution.published or execution.committed)
        )
    if expected not in {"accept", "retain"}:
        raise ValueError(f"Unknown expectation {expected}")
    accepted = bool(
        execution
        and not execution.query
        and result.termination == "end"
        and any(r.viable and r.operations for r in execution.readings)
    )
    return accepted and (
        expected == "accept" or (execution.published and execution.unresolved)
    )


def _score(engine, turn, result):
    if len(turn.keys() & {"answer_concept", "probe", "expect"}) != 1:
        raise ValueError(f"Expected one target for {turn}")
    if "expect" in turn:
        expected = turn["expect"]
        row = {"kind": expected, "matched": _observation(result, expected)}
        if "subject" in turn:
            if not all(
                turn[k] in engine.knowledge.concepts
                for k in ("subject", "attribute", "value")
            ):
                raise ValueError(f"Invalid subject probe for {turn}")
            row.update(_subjects(engine, turn))
        return row
    target = turn.get("answer_concept", turn.get("probe"))
    if target not in engine.knowledge.concepts:
        raise ValueError(f"Unknown target {target}")
    row = _answer(result, target)
    if "probe" in turn:
        row["kind"] = "probe"
        del row["matched"]
        if "baseline" in turn:
            row["baseline"] = turn["baseline"]
    return row


def _summary(records):
    totals = Counter(r["kind"] for r in records if "matched" in r)
    matches = Counter(r["kind"] for r in records if r.get("matched"))
    summary = {
        kind: {"matched": matches[kind], "total": count}
        for kind, count in totals.items()
    }
    ranked = [r for r in records if "rank" in r and r["kind"] != "probe"]
    summary["ranking"] = {
        "targets": len(ranked),
        "unique_first": sum(r["rank"] == 1 and not r["tied"] for r in ranked),
        "missing": sum(r["rank"] is None for r in ranked),
    }
    summary["inference_ms"] = fsum(r["ms"] for r in records)
    return summary


def measure(knowledge, cases, references, *, budget=EvaluationBudget()):
    records = []
    generation = []
    seen = set()
    probes = {}
    for case in cases:
        name = case["id"]
        if name in seen or not case["turns"]:
            raise ValueError(f"Duplicate or empty case {name}")
        seen.add(name)
        engine = Engine(knowledge)
        for index, turn in enumerate(case["turns"], 1):
            start = perf_counter()
            result = engine.infer(turn["text"], budget=budget)
            row = {
                "case": name,
                "turn": index,
                "text": turn["text"],
                "ms": 1000 * (perf_counter() - start),
            }
            execution = result.execution
            row.update(
                termination=result.termination,
                published=bool(execution and execution.published),
                unresolved=bool(execution and execution.unresolved),
                interpretations=len(execution.readings) if execution else 0,
            )
            row.update(_score(engine, turn, result))
            records.append(row)
            if row["kind"] == "probe":
                key = (name, row["text"], row["target"])
                if key in probes:
                    raise ValueError(f"Duplicate probe {key}")
                probes[key] = row
            key = (name, index)
            if key in references and row["kind"] == "answer":
                actual = engine.render(result) if row["matched"] else None
                generation.append(
                    {
                        "case": name,
                        "turn": index,
                        "expected": references[key],
                        "actual": actual,
                        "evaluated": row["matched"],
                        "exact": actual == references[key] if row["matched"] else None,
                    }
                )
    if not records or len(generation) != len(references):
        raise ValueError("Missing inference cases or unmatched generation references")
    for row in probes.values():
        if "baseline" in row:
            base = probes[row["baseline"], row["text"], row["target"]]
            row["weight_delta"] = row["weight"] - base["weight"]
    return (
        {"summary": _summary(records), "records": records},
        {
            "summary": {
                "references": len(generation),
                "evaluated": sum(r["evaluated"] for r in generation),
                "exact": sum(r["exact"] is True for r in generation),
            },
            "records": generation,
        },
    )


def run(dataset, split, *, budget=EvaluationBudget()):
    def load(suite):
        root = dataset / "evaluation" / suite / "en"
        if split != "all":
            root /= split
        for path in sorted(root.rglob("*.json")):
            yield from json.loads(path.read_text(encoding="utf-8"))

    refs = {}
    for row in load("generation"):
        key = row["case"], row["turn"]
        if key in refs or not row["expected"]:
            raise ValueError(f"Invalid generation reference {key}")
        refs[key] = row["expected"]
    if not refs:
        raise ValueError("Missing generation references")
    return measure(
        load_knowledge(dataset), list(load("inference")), refs, budget=budget
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, nargs="?", default=Path("datasets/spatial-world")
    )
    parser.add_argument(
        "--split", choices=("all", "development", "challenge"), default="all"
    )
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    budget = EvaluationBudget(max_steps=args.max_steps)
    inference, generation = run(args.dataset, args.split, budget=budget)
    inference["max_steps_per_request"] = args.max_steps
    # Measure allocations in a separate run to keep wall timings uncontaminated.
    tracemalloc.start()
    try:
        run(args.dataset, args.split, budget=budget)
        inference["summary"]["suite_peak_bytes"] = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    args.reports.mkdir(parents=True, exist_ok=True)
    for name, report in (("inference", inference), ("generation", generation)):
        print(name, json.dumps(report["summary"]))
        (args.reports / f"{name}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
