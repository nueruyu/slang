"""Measure retained structures, relation preparation and first semantic result."""

import argparse
import json
from statistics import median
from time import perf_counter

from slang_language import Engine, load_knowledge


def measure(knowledge, count):
    task = Engine(knowledge).evaluate("")
    source = task.source
    try:
        start = perf_counter()
        for word in ["light"] * count + ["cup"]:
            source.add(word)
        chart_seconds = perf_counter() - start
        start = perf_counter()
        for _ in source.prepare():
            pass
        relation_seconds = perf_counter() - start
        start = perf_counter()
        first = next(source.interpretations(), None)
        first_seconds = perf_counter() - start
        return {
            "modifiers": count,
            "roots": len(source.chart.formations),
            "chart_nodes": sum(map(len, source.chart.spans.values())),
            "chart_seconds": chart_seconds,
            "relation_seconds": relation_seconds,
            "first_semantic_seconds": first_seconds,
            "has_result": first is not None,
        }
    finally:
        task.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[2, 4, 6, 8])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    knowledge = load_knowledge("datasets/spatial-world")
    for count in args.counts:
        rows = [measure(knowledge, count) for _ in range(args.repeats)]
        result = dict(rows[0])
        for key in result:
            if key.endswith("_seconds"):
                result[key] = round(median(row[key] for row in rows), 6)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
