"""Run a frozen-model operation generalization experiment."""

import argparse
import json
from pathlib import Path

from slang_core.inference import EvaluationBudget
from slang_language import Knowledge, load_knowledge

from .evaluation import Case, evaluate, load_cases
from .spatial_cases import extend_vocabulary, held_out_cases, scale_cases

_DEFAULT_MODEL = Path("examples/minimal-world/knowledge.json")


def _run(
    name: str,
    knowledge: Knowledge,
    cases: tuple[Case, ...],
    *,
    budget=EvaluationBudget(),
) -> dict[str, object]:
    return {
        "name": name,
        "vocabulary": len(knowledge.lexicon.entries),
        "concepts": len(knowledge.concepts),
        "lexical_concepts": len(knowledge.lexicon.concept_ids),
        "results": evaluate(knowledge, cases, budget=budget),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=_DEFAULT_MODEL)
    parser.add_argument("--unused-per-kind", type=int, default=24)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    budget = EvaluationBudget(max_steps=args.max_steps)
    if args.unused_per_kind < 1:
        parser.error("--unused-per-kind must be positive")

    base = load_knowledge(args.model)
    development = load_cases(args.model.parent, "challenge")
    cases = held_out_cases(development)
    small = extend_vocabulary(base)
    large = extend_vocabulary(base, unused_per_kind=args.unused_per_kind)
    matched = scale_cases(cases)
    report = {
        "base_model": str(args.model),
        "max_steps_per_request": args.max_steps,
        "excluded_development_cases": [case["id"] for case in development],
        "unused_concepts_added_per_kind": args.unused_per_kind,
        "runs": [
            _run("held-out", small, cases, budget=budget),
            _run("matched-small", small, matched, budget=budget),
            _run("matched-large", large, matched, budget=budget),
        ],
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        # Keep CI logs compact; the complete failed turns are in the report.
        for run in report["runs"]:
            run["results"] = {
                key: value for key, value in run["results"].items() if key != "failures"
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
