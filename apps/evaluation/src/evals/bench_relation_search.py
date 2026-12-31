"""Measure relation-search latency and recall against exhaustive candidates."""

import argparse
import gc
import json
from math import exp, isclose
from statistics import median
from time import perf_counter

from slang_core.inference import EvaluationPhase
from slang_language import Engine, load_knowledge


def collect(knowledge, text, seconds=None):
    gc.collect()
    task = Engine(knowledge).evaluate(text)
    source = task.source
    start = perf_counter()
    deadline = float("inf") if seconds is None else start + seconds
    prepared = False
    rows = []
    try:
        preparation = iter(source.prepare())
        while perf_counter() < deadline:
            try:
                next(preparation)
            except StopIteration:
                prepared = True
                break
        preparation_seconds = perf_counter() - start
        if prepared:
            formation_source = source.formation_source
            # Also run against the pre-change revision using its public iterator.
            relations = (
                formation_source.relation_steps()
                if hasattr(formation_source, "relation_steps")
                else iter(formation_source.relations)
            )
            while perf_counter() < deadline:
                item = next(relations, None)
                if item is None:
                    break
                completed = perf_counter()
                if completed <= deadline and not isinstance(item, EvaluationPhase):
                    rows.append(item)
        return rows, perf_counter() - start, preparation_seconds, prepared
    finally:
        task.close()


def signature(relation):
    return relation.formation, relation.inferred_attributes, relation.ownership_context


def benchmark(knowledge, text, budgets, repeats):
    full, elapsed, preparation, _ = collect(knowledge, text)
    ordered = sorted(full, key=lambda r: r.log_weight, reverse=True)
    best = ordered[0].log_weight
    cutoff = ordered[min(4, len(ordered) - 1)].log_weight
    targets = {signature(r) for r in ordered if r.log_weight >= cutoff}
    yield {
        "input": text,
        "budget_ms": None,
        "count": len(full),
        "elapsed_ms": round(elapsed * 1000, 3),
        "preparation_ms": round(preparation * 1000, 3),
        "top5_with_ties": len(targets),
    }
    for budget in budgets:
        samples = []
        for _ in range(repeats):
            rows, elapsed, preparation, prepared = collect(knowledge, text, budget)
            found = {signature(r) for r in rows}
            strongest = max((r.log_weight for r in rows), default=float("-inf"))
            samples.append(
                {
                    "count": len(rows),
                    "elapsed_ms": elapsed * 1000,
                    "preparation_ms": preparation * 1000,
                    "overrun_ms": max(0, elapsed - budget) * 1000,
                    "top5_recall": len(found & targets) / len(targets),
                    "best_weight_ratio": exp(strongest - best),
                    "found_best": isclose(strongest, best),
                    "prepared": prepared,
                }
            )
        yield {
            "input": text,
            "budget_ms": budget * 1000,
            **{
                key: round(median(row[key] for row in samples), 4) for key in samples[0]
            },
            "best_found_runs": sum(row["found_best"] for row in samples),
            "repeats": repeats,
            "top5_recall_min": round(min(row["top5_recall"] for row in samples), 4),
            "top5_recall_max": round(max(row["top5_recall"] for row in samples), 4),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--text", action="append")
    args = parser.parse_args()
    cases = args.text or [
        "red cup is light",
        "dog moves red cup to garden",
        "light light cup is red",
        "light " * 8 + "cup",
    ]
    knowledge = load_knowledge("datasets/spatial-world")
    for text in cases:
        for row in benchmark(knowledge, text, args.budgets, args.repeats):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
