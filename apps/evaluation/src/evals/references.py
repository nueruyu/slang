"""Compare reference policies on identical dialogues, at two answer resolutions."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from slang_language import Engine, Knowledge, load_knowledge
from slang_language.language import Lexicon

from .measure import ranking

_SOURCES = frozenset({"memory", "labels", "composition"})


def fixed_descriptions(knowledge: Knowledge, shape_id: str = "noun") -> Knowledge:
    """Closed control for experiments explicitly assuming stable identities."""
    return _with_sources(knowledge, shape_id, _SOURCES, frozenset())


def open_descriptions(knowledge: Knowledge, shape_id: str) -> Knowledge:
    return _with_sources(knowledge, shape_id, frozenset(), _SOURCES)


def _with_sources(knowledge, shape_id, source, target):
    """Vary one shape in memory. Leave explicit bindings and the source data intact."""
    if shape_id not in knowledge.shapes:
        raise ValueError(f"Unknown shape {shape_id}")

    def resolve(shape):
        if shape and shape.id == shape_id and shape.sources == source:
            return replace(shape, sources=target)
        return shape

    return replace(
        knowledge,
        bindings={key: resolve(shape) for key, shape in knowledge.bindings.items()},
        lexicon=Lexicon(
            {
                word: tuple(
                    replace(sense, shape=resolve(sense.shape)) for sense in senses
                )
                for word, senses in knowledge.lexicon.entries.items()
            }
        ),
    )


def _answer(engine, result, target):
    """Project only singleton labels. Never discard an unresolved competitor."""
    execution = result.execution
    weights = defaultdict(float)
    agreed = None
    if execution and execution.query:
        agreed = execution.answer
        for candidate in execution.candidates:
            label = engine.answer_label(candidate.value)
            weights[label] += candidate.weight
    exact = agreed == target
    identified = engine.answer_label(agreed) == target
    return {
        "exact_id": exact,
        "agreed_address_with_label": identified,
        "label_consensus": set(weights) == {target},
        **ranking(weights, target),
    }


def evaluate(knowledge, cases):
    rows = []
    for case in cases:
        engine = Engine(knowledge)
        for i, turn in enumerate(case["turns"], 1):
            result = engine.infer(turn["text"])
            if "answer_concept" not in turn:
                continue
            target = turn["answer_concept"]
            if target not in knowledge.concepts:
                raise ValueError(f"Unknown target {target}")
            rows.append(
                {
                    "case": case["id"],
                    "turn": i,
                    "text": turn["text"],
                    **_answer(engine, result, target),
                }
            )
    if not rows:
        raise ValueError("No answer targets")
    return {
        "summary": {
            "answers": len(rows),
            "exact_id": sum(r["exact_id"] for r in rows),
            "agreed_address_with_label": sum(
                r["agreed_address_with_label"] for r in rows
            ),
            "label_consensus": sum(r["label_consensus"] for r in rows),
            "label_unique_first": sum(r["rank"] == 1 and not r["tied"] for r in rows),
        },
        "records": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, nargs="?", default=Path("datasets/spatial-world")
    )
    parser.add_argument(
        "--split", choices=("all", "development", "challenge"), default="all"
    )
    parser.add_argument("--shape", default="noun")
    parser.add_argument("--report", type=Path, default=Path("reports/references.json"))
    args = parser.parse_args()
    world = load_knowledge(args.dataset)
    root = args.dataset / "evaluation/inference/en"
    if args.split != "all":
        root /= args.split
    cases = [
        case
        for path in sorted(root.rglob("*.json"))
        for case in json.loads(path.read_text())
    ]
    reports = {
        "baseline": evaluate(fixed_descriptions(world, args.shape), cases),
        "open": evaluate(open_descriptions(world, args.shape), cases),
    }
    for name, report in reports.items():
        print(name, report["summary"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
