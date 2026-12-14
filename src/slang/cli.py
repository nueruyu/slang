import argparse
import json
import sys
from pathlib import Path

from . import Engine, TurnResult, load_knowledge
from .inference import LodSearchPolicy, Score


def _score_trace(score: Score) -> dict[str, object]:
    return {
        "score": score.total,
        "lexical_log_prior": score.lexical_log_prior,
        "semantic_penalty": score.semantic_penalty,
        "compatible": score.compatible,
        "slots": [
            {
                "errors": dict(slot.errors),
                "abstraction_errors": [
                    dict(errors) for errors in slot.abstraction_errors
                ],
            }
            for slot in score.slots
        ],
        "relations": [
            {
                "left_role": item.relation.left_role,
                "right_role": item.relation.right_role,
                "weight": item.relation.weight,
                "errors": dict(item.errors),
                "penalty": item.penalty,
            }
            for item in score.relations
        ],
    }


def _print_trace(result: TurnResult) -> None:
    inference = result.inference
    evaluation = result.evaluation
    trace = {
        "unrecognized_words": inference.unrecognized_words,
        "selected_rule": inference.selected.rule_id if inference.selected else None,
        "selected_senses": inference.selected.senses if inference.selected else None,
        "reference_candidate_count": inference.reference_candidate_count,
        "evaluated_combinations": inference.evaluated_combinations,
        "pruned": inference.pruned,
        "lod_levels": [
            {
                "depth": level.depth,
                "evaluated": level.evaluated,
                "retained": [
                    {
                        "rule": item.rule_id,
                        "members": item.members,
                        "vectors": [dict(vector.coordinates) for vector in item.vectors],
                        **_score_trace(item.score),
                    }
                    for item in level.retained
                ],
            }
            for level in inference.lod_levels
        ],
        "candidates": [
            {
                "rule": candidate.rule_id,
                "senses": candidate.senses,
                "predicate": candidate.expression.predicate,
                "arguments": dict(candidate.expression.arguments),
                **_score_trace(candidate.score),
            }
            for candidate in inference.candidates
        ],
        "memory": (
            {
                "operation": evaluation.rule.operation,
                "relation": evaluation.rule.relation,
                "subject": evaluation.subject,
                "previous": evaluation.previous_value,
                "value": evaluation.value,
            }
            if evaluation is not None else None
        ),
    }
    print(json.dumps(trace, ensure_ascii=False, indent=2), file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a slang semantic experiment")
    parser.add_argument("knowledge", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--search", choices=("exhaustive", "lod"), default="exhaustive")
    parser.add_argument("--lod-levels", type=int, default=LodSearchPolicy.levels)
    parser.add_argument("--lod-bins", type=int, default=LodSearchPolicy.bins)
    parser.add_argument("--lod-beam-width", type=int, default=LodSearchPolicy.beam_width)
    args = parser.parse_args()
    lod = (
        LodSearchPolicy(args.lod_levels, args.lod_bins, args.lod_beam_width)
        if args.search == "lod"
        else None
    )
    engine = Engine(load_knowledge(args.knowledge), lod=lod)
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
            _print_trace(result)
        if result.output is not None:
            print(result.output)


if __name__ == "__main__":
    main()
