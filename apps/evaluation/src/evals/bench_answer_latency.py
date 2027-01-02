"""Measure returned answer quality over elapsed time, without exhaustive completion.

Run revisions sequentially in fresh processes. Loading vocabulary and optional
initial facts is outside the timer. Input preparation, relation/semantic work,
result retrieval and lexical rendering are inside it. Expected values score the
benchmark only; they never affect exploration or stop it early.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter


def leading_interpretation(task, result, concept, count):
    """Find an expected formation that actually contributes a leading answer."""
    from slang_core.inference._comparison import world_comparisons
    from slang_core.models.possibility import log_score

    def occurrences(node):
        found = {}
        if isinstance(node.source.key, int):
            found[node.source.key] = node.source.concept.id
        for child in node.arguments:
            if child is not None:
                found.update(occurrences(child))
        return found

    stage = task._stages[-1]
    scale = stage.parent_scale if stage.complete else 0.0
    top = result.answers[0].log_weight
    for parent in stage.parents:
        if not parent.path.valid or parent.entry is None:
            continue
        offset = parent.path.log_weight - parent.path.world.support.log_weight - scale
        for reading in parent.entry.items:
            if not reading.viable:
                continue
            seen = occurrences(reading.formation)
            if any(seen.get(i) != concept for i in range(count)):
                continue
            weight = log_score(
                reading.log_prior,
                world_comparisons(
                    parent.memory.heap, reading.comparisons, parent.query.local
                ),
                stage.confidence,
            )
            for outcome in parent.query.readings:
                if outcome.read not in reading.operations or not isclose(
                    outcome.weight, weight, abs_tol=1e-12
                ):
                    continue
                if any(
                    isclose(row.log_weight + offset, top, abs_tol=1e-12)
                    for row in outcome.candidates(parent.query._prior + outcome.weight)
                ):
                    return {
                        "occurrences": seen,
                        "target": repr(outcome.read.target),
                        "log_weight": top,
                    }
    return None


def measure(args, *, engine_type=None):
    from slang_core.inference import SearchBudget
    from slang_core.models.memory import members
    from slang_language import Engine, load_knowledge

    engine = (engine_type or Engine)(load_knowledge(args.dataset))
    if args.facts:
        worlds = json.loads(args.facts.read_text())
        engine.memory.publish(
            [
                {(subject, axis): value for subject, axis, value in rows}
                for rows in worlds
            ]
        )
    gc.collect()
    started = perf_counter()
    task = engine.evaluate(args.text)
    changes = []
    previous = None
    first_top = None
    first_top_readings = None
    first_interpretation = None
    witness = None
    stable_top = None
    complete = False
    result = None
    ceiling = max(args.seconds)
    try:
        while (remaining := ceiling - (perf_counter() - started)) > 0:
            result = task.run(
                SearchBudget(total_seconds=min(args.poll_seconds, remaining)),
                limit=args.limit,
            )
            answers = [
                {
                    "value": sorted(map(str, members(row.value))),
                    "output": (
                        " ".join(
                            engine.knowledge.lexicon.realize(value)
                            for value in sorted(members(row.value), key=str)
                        )
                        or None
                    )
                    if members(row.value) <= engine.knowledge.lexicon.concept_ids
                    else None,
                    "attribute": str(row.attribute),
                    "log_weight": row.log_weight,
                }
                for row in result.answers
            ]
            elapsed = perf_counter() - started
            complete = result.meaning_complete
            leaders = (
                [
                    a
                    for a in answers
                    if isclose(
                        a["log_weight"],
                        answers[0]["log_weight"],
                        rel_tol=0,
                        abs_tol=1e-12,
                    )
                ]
                if answers
                else []
            )
            expected_top = bool(leaders) and all(
                a["value"] == [args.expected] for a in leaders
            )
            if (
                expected_top
                and first_interpretation is None
                and getattr(args, "expected_modifier", None)
            ):
                witness = leading_interpretation(
                    task, result, args.expected_modifier, args.modifier_count
                )
                elapsed = perf_counter() - started
                if witness is not None and elapsed <= ceiling:
                    first_interpretation = elapsed
                    witness["readings"] = len(result.readings)
            if elapsed <= ceiling:
                if expected_top and first_top is None:
                    first_top = elapsed
                    first_top_readings = len(result.readings)
                if expected_top:
                    if stable_top is None:
                        stable_top = elapsed
                else:
                    stable_top = None
            snapshot = {
                "answers": answers,
                "expected_top": expected_top,
                "complete": complete,
                "weights_complete": getattr(result, "weights_complete", complete),
            }
            if snapshot != previous:
                changes.append({"seconds": elapsed, **snapshot})
                previous = snapshot
            if complete:
                break
        elapsed = perf_counter() - started
    finally:
        task.close()
    return {
        "first_expected_top_seconds": first_top,
        "first_expected_top_readings": first_top_readings,
        "first_expected_interpretation_seconds": first_interpretation,
        "expected_interpretation_witness": witness,
        "retained_expected_top_seconds": stable_top,
        "return_seconds": elapsed,
        "complete": complete,
        "completed_observations": len(task.executions),
        "current_readings": len(result.readings) if result else 0,
        "checkpoints": [
            {
                "seconds": seconds,
                "result": next(
                    (s for s in reversed(changes) if s["seconds"] <= seconds), None
                ),
            }
            for seconds in args.seconds
        ],
        "changes": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--expected", required=True, help="Expected answer concept ID")
    parser.add_argument("--dataset", default="datasets/spatial-world")
    parser.add_argument(
        "--facts", type=Path, help="JSON worlds of [subject, axis, value]"
    )
    parser.add_argument("--seconds", type=float, nargs="+", default=[0.1, 0.3, 1, 3])
    parser.add_argument("--poll-seconds", type=float, default=0.01)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if (
        any(not isfinite(t) or t <= 0 for t in [*args.seconds, args.poll_seconds])
        or args.limit <= 0
        or args.repeats <= 0
    ):
        parser.error("Times, limit and repeats must be positive")
    if args.child:
        print(json.dumps(measure(args)))
        return
    if args.baseline is None:
        parser.error("--baseline is required for a matched comparison")
    current = Path(__file__).resolve().parents[4]
    revisions = {"before": args.baseline.resolve(), "after": current}
    for root in revisions.values():
        if not (root / "packages/core/src/slang_core").is_dir():
            parser.error(f"Missing core source under {root}")
    samples = {name: [] for name in revisions}
    command = [
        sys.executable,
        __file__,
        "--child",
        "--dataset",
        str(Path(args.dataset).resolve()),
        "--text",
        args.text,
        "--expected",
        args.expected,
        "--seconds",
        *map(str, args.seconds),
        "--poll-seconds",
        str(args.poll_seconds),
        "--limit",
        str(args.limit),
    ]
    if args.facts:
        command += ["--facts", str(args.facts.resolve())]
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
                    timeout=max(args.seconds) + 10,
                    check=True,
                )
            except subprocess.TimeoutExpired:
                print(json.dumps({"revision": name, "unresponsive": True}), flush=True)
                continue
            except subprocess.CalledProcessError as error:
                sys.stderr.write(error.stderr)
                raise
            sample = json.loads(process.stdout)
            samples[name].append(sample)
            print(json.dumps({"revision": name, **sample}), flush=True)
    summary = {}
    for metric in ("first_expected_top_seconds", "retained_expected_top_seconds"):
        summary[metric] = {}
        for name, group in samples.items():
            times = [
                s[metric]
                for s in group
                if s[metric] is not None and s[metric] <= max(args.seconds)
            ]
            summary[metric][name] = {
                "reached": len(times),
                "trials": args.repeats,
                "median": median(times) if times else None,
                "range": [min(times), max(times)] if times else None,
            }
    print(
        json.dumps(
            {
                "text": args.text,
                "expected": args.expected,
                **summary,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
