"""Evaluate generated output without using gold labels as knowledge."""

import argparse
import json
from pathlib import Path

from slang_language import load_knowledge

from .evaluation import evaluate, load_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, nargs="?", default=Path("datasets/spatial-world")
    )
    parser.add_argument(
        "--split", choices=("all", "development", "challenge"), default="all"
    )
    args = parser.parse_args()

    knowledge = load_knowledge(args.dataset)
    directory = args.dataset if args.dataset.is_dir() else args.dataset.parent
    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "vocabulary": len(knowledge.lexicon.entries),
        "concepts": len(knowledge.concepts),
        "lexical_concepts": len(knowledge.lexicon.concept_ids),
        "results": evaluate(knowledge, load_cases(directory, args.split)),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
