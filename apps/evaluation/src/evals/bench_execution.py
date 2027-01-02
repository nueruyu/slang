"""Measure complete inference, including memory updates, in isolated processes.

Use the same script with another checkout on PYTHONPATH for baseline runs.
A timeout stops only the measurement; it does not alter model alternatives.
Profiling overhead is reported separately from ordinary elapsed time.
"""

import argparse
import cProfile
import json
import os
import pstats
import resource
import subprocess
import sys
import time

CASES = {
    "short": ["red cup is light"],
    "learning": ["unseen move to kitchen", "unseen is red"],
    "reuse": ["unseen move to kitchen", "unseen is red", "unseen where"],
    "ambiguous": ["light light light light cup"],
    "transfer": [
        "dog moves red cup to garden",
        "blue cup moved to kitchen",
        "red cup where",
    ],
}


def measure(name, profile):
    from slang_language import Engine, load_knowledge

    engine = Engine(load_knowledge("datasets/spatial-world"))
    profiler = cProfile.Profile() if profile else None
    if profiler:
        profiler.enable()
    total = time.perf_counter()
    for text in CASES[name]:
        start = time.perf_counter()
        result = engine.infer(text)
        print(
            json.dumps(
                {
                    "case": name,
                    "text": text,
                    "seconds": time.perf_counter() - start,
                    "worlds": len(tuple(engine.memory.parents())),
                    "interpretations": len(result.execution.readings),
                    "answers": len(result.execution.candidates),
                    "profiled": profile,
                }
            ),
            flush=True,
        )
    elapsed = time.perf_counter() - total
    if profiler:
        profiler.disable()
        stats = pstats.Stats(profiler)
        functions = []
        for (filename, line, function), (
            primitive,
            calls,
            own,
            cumulative,
            _,
        ) in sorted(stats.stats.items(), key=lambda item: -item[1][3])[:35]:
            functions.append(
                {
                    "file": filename,
                    "line": line,
                    "function": function,
                    "calls": calls,
                    "own_seconds": own,
                    "cumulative_seconds": cumulative,
                }
            )
        print(json.dumps({"case": name, "profile": functions}), flush=True)
    print(
        json.dumps(
            {
                "case": name,
                "total_seconds": elapsed,
                "process_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if args.child:
        measure(args.case[0], args.profile)
        return
    for name in [name for name in (args.case or CASES) for _ in range(args.repeat)]:
        command = [sys.executable, __file__, "--child", "--case", name]
        if args.profile:
            command.append("--profile")
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                env=os.environ.copy(),
            )
            print(result.stdout, end="", flush=True)
            if result.returncode:
                print(
                    json.dumps({"case": name, "error": result.stderr[-2000:]}),
                    flush=True,
                )
        except subprocess.TimeoutExpired as error:
            if error.stdout:
                print(
                    error.stdout.decode()
                    if isinstance(error.stdout, bytes)
                    else error.stdout,
                    end="",
                    flush=True,
                )
            print(
                json.dumps({"case": name, "timeout_seconds": args.timeout}), flush=True
            )


if __name__ == "__main__":
    main()
