"""Compare time to a plausible leading answer with opt-in continuation search."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from evals.bench_answer_latency import measure
from evals.continuation_search import ContinuationEngine
from evals.feedback_search import FeedbackEngine
from slang_language import Engine
from slang_language.language import Lexicon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("baseline", "continuation", "feedback"))
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("baseline", "continuation", "feedback"),
        default=["baseline", "continuation"],
    )
    parser.add_argument("--prefix-seconds", type=float, default=0.005)
    parser.add_argument("--dataset", default="datasets/spatial-world")
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--text", default=" ".join(["light"] * 8 + ["cup", "where?"]))
    parser.add_argument("--expected", default="kitchen")
    parser.add_argument("--expected-modifier")
    parser.add_argument("--modifier-count", type=int, default=8)
    parser.add_argument(
        "--seconds", type=float, nargs="+", default=[0.1, 0.3, 1, 3, 10]
    )
    parser.add_argument("--poll-seconds", type=float, default=0.005)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--hash-seed", default="0")
    parser.add_argument("--reverse-meanings", action="store_true")
    args = parser.parse_args()
    if args.method:

        def create(knowledge):
            if args.reverse_meanings:
                knowledge = replace(
                    knowledge,
                    lexicon=Lexicon(
                        {
                            word: tuple(reversed(senses))
                            for word, senses in knowledge.lexicon.entries.items()
                        }
                    ),
                )
            cls = {
                "baseline": Engine,
                "continuation": ContinuationEngine,
                "feedback": FeedbackEngine,
            }[args.method]
            return (
                cls(knowledge, prefix_seconds=args.prefix_seconds)
                if cls is FeedbackEngine
                else cls(knowledge)
            )

        result = measure(args, engine_type=create)
        print(
            json.dumps(
                {
                    "method": args.method,
                    "reverse_meanings": args.reverse_meanings,
                    "hash_seed": os.environ.get("PYTHONHASHSEED"),
                    "prefix_seconds": args.prefix_seconds
                    if args.method == "feedback"
                    else None,
                    **result,
                }
            ),
            flush=True,
        )
        return
    for trial in range(args.trials):
        # Alternate method order to reduce systematic warmup/load bias.
        methods = tuple(args.methods)
        if trial % 2:
            methods = tuple(reversed(methods))
        for method in methods:
            command = [
                sys.executable,
                "-m",
                "evals.bench_continuation",
                *sys.argv[1:],
                "--method",
                method,
            ]
            process = subprocess.run(
                command,
                env=os.environ | {"PYTHONHASHSEED": args.hash_seed},
                capture_output=True,
                text=True,
                timeout=max(args.seconds) + 20,
                check=True,
            )
            print(
                json.dumps({"trial": trial + 1, **json.loads(process.stdout)}),
                flush=True,
            )


if __name__ == "__main__":
    main()
