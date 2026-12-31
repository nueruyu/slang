"""Measure cooperative budgets, including incomplete relation exploration."""

import argparse
import json
from time import perf_counter

from slang_core.possibility import EvaluationBudget
from slang_language import Engine, load_knowledge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relation-seconds", type=float, default=0.1)
    parser.add_argument("--meaning-seconds", type=float, default=0.1)
    args = parser.parse_args()
    budget = EvaluationBudget(args.relation_seconds, args.meaning_seconds)
    cases = (
        ((), "red cup is light"),
        ((), "light light light light cup"),
        (("dog moves red cup to garden",), "blue cup moved to kitchen"),
    )
    for prefix, text in cases:
        engine = Engine(load_knowledge("datasets/spatial-world"))
        for previous in prefix:
            engine.infer(previous)
        task = engine.evaluate(text)
        started = perf_counter()
        try:
            result = task.run(budget)
            print(
                json.dumps(
                    {
                        "prefix": prefix,
                        "input": text,
                        "seconds": perf_counter() - started,
                        "relation_complete": result.relation_complete,
                        "meaning_complete": result.meaning_complete,
                        "computed_readings": len(result.readings),
                        "completed_worlds": len(result.worlds),
                        "published": bool(
                            result.execution and result.execution.published
                        ),
                    }
                ),
                flush=True,
            )
        finally:
            task.close()


if __name__ == "__main__":
    main()
