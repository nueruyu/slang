import argparse
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

from slang_core.models.possibility import Evidence
from slang_language import Engine, load_knowledge


def _build(arguments: list[str]) -> None:
    from subprocess import CalledProcessError

    from slang_language.implementations.loading._wordnet import build_wordnet

    parser = argparse.ArgumentParser(prog="slang build")
    parser.add_argument("dataset", choices=["wordnet"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(arguments)
    try:
        print(json.dumps(build_wordnet(args.data_dir), sort_keys=True))
    except (ValueError, OSError, CalledProcessError) as error:
        parser.error(str(error))


def _trace_value(value):
    if isinstance(value, frozenset):
        return sorted(value, key=repr)
    if isinstance(value, Evidence):
        # Replay inputs remain internal; expose the numeric factor used for scoring.
        return {
            key: item for key, item in vars(value).items() if not key.startswith("_")
        }
    if is_dataclass(value):
        return asdict(value) or {"kind": type(value).__name__.lower()}
    raise TypeError(type(value).__name__)


def main() -> None:
    if sys.argv[1:2] == ["build"]:
        _build(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description="Run a contextual semantic experiment")
    parser.add_argument("knowledge", type=Path)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    engine = Engine(load_knowledge(args.knowledge))
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text.strip():
            continue
        result = engine.interact(text)
        if args.trace:
            # SemanticVector coordinates are immutable mappings. Avoid deep-copying them.
            trace = {
                "termination": result.termination,
                "unrecognized_words": result.unrecognized_words,
                "concepts": result.concepts,
            }
            if result.execution:
                trace["operations"] = [
                    {
                        "log_prior": r.formation.log_prior,
                        "partitions": sorted(r.formation.partitions),
                        "viable": r.viable,
                        "comparisons": [asdict(c) for c in r.comparisons],
                        "conflicts": sorted(r.conflicts),
                        "expression": r.expression,
                        "expectations": [asdict(e) for e in r.expectations],
                        "effects": [asdict(e) for e in r.operations],
                    }
                    for r in result.execution.readings
                ]
                trace["committed"] = list(result.execution.committed)
                trace["unresolved"] = result.execution.unresolved
                trace["answer"] = result.execution.answer
                trace["verification"] = result.execution.verification
                trace["proposed"] = result.execution.proposed
                trace["answer_candidates"] = [
                    {
                        "attribute": c.attribute,
                        "value": c.value,
                        "weight": c.weight,
                        "log_weight": c.log_weight,
                    }
                    for c in result.execution.candidates
                ]
                trace["branches"] = [
                    {
                        "patch": list(patch),
                        "weight": support.weight,
                        "log_weight": support.log_weight,
                        "evidence": support.evidence,
                    }
                    for patch, support in engine.memory.branches
                ]
            print(
                json.dumps(trace, default=_trace_value, ensure_ascii=False, indent=2),
                file=sys.stderr,
            )
        if result.output is not None:
            print(result.output)


if __name__ == "__main__":
    main()
