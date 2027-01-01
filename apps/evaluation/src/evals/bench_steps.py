"""Compare fixed exploration budgets with a time-censored exhaustive search."""

import argparse
import gc
import json
import os
from math import isclose
from pathlib import Path
from time import perf_counter

from slang_core.inference import EvaluationBudget
from slang_core.memory import members
from slang_language import Engine, load_knowledge


def measure(case, steps, seconds):
    engine = Engine(load_knowledge(case["dataset"]))
    if case.get("facts"):
        engine.memory.publish(
            [{(subject, axis): value for subject, axis, value in case["facts"]}]
        )
    gc.collect()
    started = perf_counter()
    task = engine.evaluate(case["text"])
    result = task.finish(EvaluationBudget(total_seconds=seconds, max_steps=steps))
    answers = result.candidates
    leaders = [
        sorted(map(str, members(answer.value)))
        for answer in answers
        if isclose(answer.log_weight, answers[0].log_weight, abs_tol=1e-12)
    ]
    elapsed = perf_counter() - started
    return {
        "case": case["id"],
        "max_steps": steps,
        "steps": task.steps,
        "seconds": elapsed,
        "exhaustive": result.exhaustive,
        "step_limit_reached": (
            not result.exhaustive and steps is not None and task.steps == steps
        ),
        "time_limit_reached": not result.exhaustive and elapsed >= seconds,
        "answer_count": len(answers),
        "leading_values": sorted({tuple(value) for value in leaders}),
        "expected_top": bool(leaders)
        and all(value == case["expected"] for value in leaders),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--max-steps", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(value < 0 for value in args.max_steps):
        parser.error("Repeats must be positive and step limits nonnegative")
    EvaluationBudget(total_seconds=args.seconds)
    cases = json.loads(args.cases.read_text())
    reports = []
    for repeat in range(args.repeats):
        limits = [None, *args.max_steps]
        if repeat % 2:
            limits.reverse()
        for case in cases:
            for steps in limits:
                row = {"repeat": repeat, **measure(case, steps, args.seconds)}
                reports.append(row)
                print(json.dumps(row), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "hash_seed": os.environ.get("PYTHONHASHSEED"),
                    "time_ceiling_seconds": args.seconds,
                    "cases": cases,
                    "results": reports,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
