import argparse
import json
import sys
from pathlib import Path

from . import Engine, TurnResult, load_knowledge


def _print_trace(result: TurnResult) -> None:
    inference = result.inference
    evaluation = result.evaluation
    trace = {
        "unrecognized_words": inference.unrecognized_words,
        "selected_rule": inference.selected.rule_id if inference.selected else None,
        "selected_senses": inference.selected.senses if inference.selected else None,
        "candidates": [
            {
                "rule": candidate.rule_id,
                "senses": candidate.senses,
                "predicate": candidate.expression.predicate,
                "arguments": dict(candidate.expression.arguments),
                "score": candidate.score.total,
                "lexical_log_prior": candidate.score.lexical_log_prior,
                "semantic_penalty": candidate.score.semantic_penalty,
                "compatible": candidate.score.compatible,
                "slots": [
                    {
                        "errors": dict(slot.errors),
                        "abstraction_errors": [
                            dict(errors) for errors in slot.abstraction_errors
                        ],
                    }
                    for slot in candidate.score.slots
                ],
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
            _print_trace(result)
        if result.output is not None:
            print(result.output)


if __name__ == "__main__":
    main()
