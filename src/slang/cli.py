import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from slang.semantic import axis_statistics

from . import Engine, load_knowledge
from .inference import InferencePolicy, OutputPolicy


def _build(arguments: list[str]) -> None:
    from subprocess import CalledProcessError

    from .wordnet import build_wordnet

    parser = argparse.ArgumentParser(prog="slang build")
    parser.add_argument("dataset", choices=["wordnet"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(arguments)
    try:
        print(json.dumps(build_wordnet(args.data_dir), sort_keys=True))
    except (ValueError, OSError, CalledProcessError) as error:
        parser.error(str(error))


def main() -> None:
    if sys.argv[1:2] == ["build"]:
        _build(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description="Run a contextual semantic experiment")
    parser.add_argument("knowledge", type=Path)
    parser.add_argument("--observation-only", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--minimum-coverage", type=float)
    parser.add_argument("--maximum-variance", type=float)
    parser.add_argument("--minimum-agreement", type=float, default=InferencePolicy.minimum_agreement)
    parser.add_argument("--levels", type=int, default=InferencePolicy.semantic_levels)
    parser.add_argument(
        "--temporal-projections", type=int, nargs="*",
        help="Semantic depths for successive temporal merges, e.g. 0 1 1 2",
    )
    parser.add_argument("--beam-width", type=int, default=InferencePolicy.beam_width)
    parser.add_argument("--context-limit", type=int, default=InferencePolicy.context_limit)
    parser.add_argument("--window-size", type=int, default=InferencePolicy.window_size)
    parser.add_argument("--feedback-iterations", type=int, default=InferencePolicy.feedback_iterations)
    parser.add_argument("--retrieval-limit", type=int, default=InferencePolicy.retrieval_limit)
    args = parser.parse_args()

    try:
        policy = InferencePolicy(
            observation_only=args.observation_only,
            semantic_levels=args.levels,
            temporal_projections=(
                tuple(args.temporal_projections) if args.temporal_projections is not None else None
            ),
            output=OutputPolicy(
                minimum_coverage=args.minimum_coverage, maximum_variance=args.maximum_variance,
            ),
            minimum_agreement=args.minimum_agreement,
            beam_width=args.beam_width,
            context_limit=args.context_limit,
            window_size=args.window_size,
            feedback_iterations=args.feedback_iterations,
            retrieval_limit=args.retrieval_limit,
        )
    except ValueError as error:
        parser.error(str(error))

    engine = Engine(load_knowledge(args.knowledge), policy=policy)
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
                "predictions": [
                    {
                        "retrieved": prediction.retrieved,
                        "decision": asdict(prediction.decision),
                        "selected": (
                            prediction.selected.concept_id if prediction.selected else None
                        ),
                        "candidates": [
                            {
                                "concept": candidate.concept_id,
                                "vector": dict(candidate.vector.coordinates),
                                "score": candidate.score,
                                "pattern_score": candidate.pattern_score,
                                "context_support": candidate.context_support,
                                "context_fit": asdict(candidate.context_fit),
                                "evidence": candidate.evidence,
                                "pattern_fit": asdict(candidate.pattern_fit) if candidate.pattern_fit else None,
                            }
                            for candidate in prediction.candidates
                        ],
                        "output_axis_statistics": {
                            level.depth: {axis: asdict(stats) for axis, stats in axis_statistics(
                                (engine.knowledge.space.project(item.vector, level.semantic_depth), item.score)
                                for item in prediction.candidates
                            ).items()}
                            for level in prediction.levels
                        },
                        "choices": prediction.choices,
                        "alternatives": [
                            {
                                "choices": path.choices,
                                "interpretation_support": path.interpretation_support,
                                "decision": asdict(path.decision),
                                "candidates": [(c.concept_id, c.score) for c in path.candidates],
                            }
                            for path in prediction.alternatives
                        ],
                        "levels": [asdict(level) for level in prediction.levels],
                        "selected_iteration": prediction.selected_iteration,
                        "senses": [asdict(item) for item in prediction.senses],
                        "interpretations": [
                            {**asdict(item), "score": item.score} for item in prediction.interpretations
                        ],
                        "element_matches": [asdict(item) for item in prediction.element_matches],
                        "refinements": [asdict(item) for item in prediction.refinements],
                    }
                    for prediction in result.predictions
                ],
            }
            if result.execution:
                trace["operations"] = [
                    {"score": r.score, "requirements": [asdict(q) for q in r.requirements],
                     "comparisons": [asdict(c) for c in r.comparisons],
                     "conflicts": sorted(r.conflicts), "effects": [asdict(e) for e in r.effects]}
                    for r in result.execution.readings
                ]
                trace["committed"] = list(result.execution.committed)
                trace["unresolved"] = result.execution.unresolved
                trace["answer"] = result.execution.answer
            print(json.dumps(trace, ensure_ascii=False, indent=2), file=sys.stderr)
        if result.output is not None:
            print(result.output)


if __name__ == "__main__":
    main()
