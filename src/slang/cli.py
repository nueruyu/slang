import argparse
import json
import sys
from pathlib import Path

from . import Engine, TurnResult, load_knowledge
from .inference import (
    LodSearchPolicy,
    MultiscaleLevelTrace,
    MultiscaleSearchPolicy,
    Score,
)


def _score_trace(score: Score) -> dict[str, object]:
    return {
        "score": score.total,
        "lexical_log_prior": score.lexical_log_prior,
        "semantic_penalty": score.semantic_penalty,
        "background_bonus": score.background_bonus,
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


def _multiscale_trace(level: MultiscaleLevelTrace) -> dict[str, object]:
    return {
        "rule": level.rule_id,
        "depth": level.depth,
        "attempt": level.attempt,
        "axes": level.axes,
        "background_ids": level.background_ids,
        "leaf_evaluations": level.leaf_evaluations,
        "pair_evaluations": level.pair_evaluations,
        "spans": [
            {
                "start": span.start,
                "stop": span.stop,
                "children": span.children,
                "evaluated": span.evaluated,
                "discarded_groups": span.discarded_groups,
                "groups": [
                    {
                        "vector": dict(group.vector.coordinates),
                        "senses": group.senses,
                        "inside": group.inside_score,
                        "outside": group.outside_score,
                        "local_score": group.local_score,
                        "background_bonus": group.background_bonus,
                        "background_id": group.background_id,
                        "members": group.member_senses,
                        "child_groups": group.child_groups,
                        "fine_score": group.fine_score,
                    }
                    for group in span.groups
                ],
            }
            for span in level.spans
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
        "multiscale_levels": [
            _multiscale_trace(level) for level in inference.multiscale_levels
        ],
        "candidates": [
            {
                "rule": candidate.rule_id,
                "senses": candidate.senses,
                "predicate": candidate.expression.predicate,
                "arguments": dict(candidate.expression.arguments),
                "vector": dict(candidate.vector.coordinates) if candidate.vector is not None else None,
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
    parser.add_argument("--search", choices=("exhaustive", "lod", "multiscale"), default="exhaustive")
    parser.add_argument("--lod-levels", type=int, default=LodSearchPolicy.levels)
    parser.add_argument("--lod-bins", type=int, default=LodSearchPolicy.bins)
    parser.add_argument("--lod-beam-width", type=int, default=LodSearchPolicy.beam_width)
    parser.add_argument("--background-limit", type=int, default=MultiscaleSearchPolicy.background_limit)
    parser.add_argument("--background-weight", type=float, default=MultiscaleSearchPolicy.background_weight)
    args = parser.parse_args()
    try:
        lod = LodSearchPolicy(args.lod_levels, args.lod_bins, args.lod_beam_width)
        multiscale = (
            MultiscaleSearchPolicy(lod, args.background_limit, args.background_weight)
            if args.search == "multiscale"
            else None
        )
    except ValueError as error:
        parser.error(str(error))
    engine = Engine(
        load_knowledge(args.knowledge),
        lod=lod if args.search == "lod" else None,
        multiscale=multiscale,
    )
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
