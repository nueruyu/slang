"""Measure actual interpretation growth without pruning or merging worlds.

Run this same file against both checkouts via PYTHONPATH. Each child process
gets a fresh vocabulary and a time limit; timeout is a measurement, not pruning.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import tracemalloc


def measure(text, execute=False):
    from slang_language import Engine, load_knowledge

    engine = Engine(load_knowledge("datasets/spatial-world"))
    tracemalloc.start()
    start = time.perf_counter()
    readings = engine.interpret(text)
    elapsed = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    row = {
        "text": text,
        "interpretations": len(readings),
        "seconds": elapsed,
        "peak_bytes": peak,
        "worlds": None,
    }
    if execute:
        engine.infer(text)
        row["worlds"] = len(tuple(engine.memory.parents()))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(measure(args.child, args.execute)))
        return
    for text in (
        "cup",
        "red cup is light",
        "light light cup",
        "light light light light cup",
        "red blue is red",
    ):
        command = [sys.executable, __file__, "--child", text]
        if args.execute:
            command.append("--execute")
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                env=os.environ.copy(),
            )
            if result.returncode:
                print(
                    json.dumps({"text": text, "error": result.stderr[-1000:]}),
                    flush=True,
                )
            else:
                print(result.stdout.strip(), flush=True)
        except subprocess.TimeoutExpired:
            print(
                json.dumps({"text": text, "timeout_seconds": args.timeout}), flush=True
            )


if __name__ == "__main__":
    main()
