"""Evaluate generated output without using gold labels as knowledge."""

import argparse
import json
from pathlib import Path

from slang import load_knowledge
from slang.inference import InferencePolicy

from .evaluation import evaluate, load_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=Path("datasets/spatial-world"))
    parser.add_argument("--observation-only", action="store_true")
    parser.add_argument("--split", choices=("all", "development", "challenge"), default="all")
    parser.add_argument("--levels", type=int, default=InferencePolicy.semantic_levels)
    parser.add_argument("--temporal-projections", type=int, nargs="*")
    parser.add_argument("--beam-width", type=int, default=InferencePolicy.beam_width)
    parser.add_argument("--retrieval-limit", type=int, default=InferencePolicy.retrieval_limit)
    parser.add_argument("--window-size", type=int, default=InferencePolicy.window_size)
    parser.add_argument("--feedback-iterations", type=int, default=InferencePolicy.feedback_iterations)
    parser.add_argument("--context-limit", type=int, default=InferencePolicy.context_limit)
    args = parser.parse_args()

    knowledge = load_knowledge(args.dataset)
    directory = args.dataset if args.dataset.is_dir() else args.dataset.parent
    policy = InferencePolicy(
        observation_only=args.observation_only,
        semantic_levels=args.levels,
        temporal_projections=(
            tuple(args.temporal_projections) if args.temporal_projections is not None else None
        ),
        beam_width=args.beam_width,
        retrieval_limit=args.retrieval_limit,
        window_size=args.window_size,
        feedback_iterations=args.feedback_iterations,
        context_limit=args.context_limit,
    )
    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "vocabulary": len(knowledge.lexicon.entries),
        "concepts": len(knowledge.concepts),
        "lexical_concepts": len(knowledge.lexicon.concept_ids),
        "alignment_paths": len(knowledge.alignment_paths),
        "results": evaluate(knowledge, load_cases(directory, args.split), policy),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
