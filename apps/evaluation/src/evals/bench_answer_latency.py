"""Measure complete response latency, verifying answer candidates across revisions.

Run sequential fresh processes for each revision to avoid CPU contention. The
timer includes all input preparation, relation/semantic work, publication, query
evaluation and rendering. Vocabulary loading and verification are outside it.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
from math import isclose
from pathlib import Path
from statistics import median
from time import perf_counter


def measure(dataset, text):
    from slang_language import Engine, load_knowledge

    engine = Engine(load_knowledge(dataset))
    gc.collect()
    started = perf_counter()
    result = engine.interact(text)
    seconds = perf_counter() - started
    candidates = sorted(
        (
            (repr(row.attribute), repr(row.value), row.log_weight)
            for row in result.execution.candidates
        )
    )
    return {
        "seconds": seconds,
        "output": result.output,
        "termination": result.termination,
        "query": result.execution.query,
        "readings": len(result.execution.readings),
        "candidates": candidates,
    }


def equal_answers(before, after):
    if any(
        before[key] != after[key]
        for key in ("output", "termination", "query", "readings")
    ):
        return False
    old, new = before["candidates"], after["candidates"]
    return len(old) == len(new) and all(
        a[:2] == b[:2] and isclose(a[2], b[2], rel_tol=0, abs_tol=1e-12)
        for a, b in zip(old, new, strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--dataset", default="datasets/spatial-world")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        print(json.dumps(measure(args.dataset, args.text)))
        return
    if args.baseline is None:
        parser.error("--baseline is required for a matched response comparison")
    if args.repeats <= 0 or args.timeout <= 0:
        parser.error("--repeats and --timeout must be positive")
    current = Path(__file__).resolve().parents[4]
    revisions = {"before": args.baseline.resolve(), "after": current}
    for root in revisions.values():
        if not (root / "packages/core/src/slang_core").is_dir():
            parser.error(f"Missing core source under {root}")
    samples = {name: [] for name in revisions}
    incomplete = []
    command = [
        sys.executable,
        __file__,
        "--child",
        "--dataset",
        str(Path(args.dataset).resolve()),
        "--text",
        args.text,
    ]
    for _ in range(args.repeats):
        for name, root in revisions.items():
            env = os.environ | {
                "PYTHONHASHSEED": "0",
                "PYTHONPATH": os.pathsep.join(
                    str(root / path)
                    for path in ("packages/core/src", "packages/language/src")
                ),
            }
            try:
                process = subprocess.run(
                    command,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=args.timeout,
                    check=True,
                )
            except subprocess.TimeoutExpired:
                incomplete.append(name)
                print(
                    json.dumps({"revision": name, "timeout": args.timeout}), flush=True
                )
                continue
            sample = json.loads(process.stdout)
            samples[name].append(sample)
            print(
                json.dumps(
                    {
                        "revision": name,
                        **{k: v for k, v in sample.items() if k != "candidates"},
                        "candidate_count": len(sample["candidates"]),
                    }
                ),
                flush=True,
            )
        if incomplete:
            print(json.dumps({"text": args.text, "incomplete_revisions": incomplete}))
            return
    first = samples["before"][0]
    matched = all(
        equal_answers(first, sample) for group in samples.values() for sample in group
    )
    times = {
        name: median(s["seconds"] for s in group) for name, group in samples.items()
    }
    print(
        json.dumps(
            {
                "text": args.text,
                "matched_answers_and_weights": matched,
                "median_seconds": times,
                "range_seconds": {
                    name: [
                        min(s["seconds"] for s in group),
                        max(s["seconds"] for s in group),
                    ]
                    for name, group in samples.items()
                },
                "reduction_percent": 100 * (1 - times["after"] / times["before"])
                if matched
                else None,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
