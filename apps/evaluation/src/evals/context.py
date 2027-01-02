"""Compare evidence sources on the same withheld polysemous targets."""

import json
from collections import Counter
from math import fsum
from pathlib import Path

from slang_language import load_vocabulary
from slang_language.implementations.learning import ContextStatistics, split_examples


def summarize(rows: list[tuple[str, dict[str, float]]]) -> dict:
    credit = []
    unique = correct = 0
    for target, scores in rows:
        best = max(scores.values())
        winners = {k for k, v in scores.items() if v == best}
        credit.append((target in winners) / len(winners))
        if len(winners) == 1:
            unique += 1
            correct += target in winners
    return {
        "unique": unique,
        "correct": correct,
        "tie_adjusted_accuracy": fsum(credit) / len(rows),
    }


def evaluate_context(output: Path, space, lexicon) -> dict:
    examples = json.loads((output / "examples.json").read_text(encoding="utf-8"))
    relations = json.loads((output / "relations.json").read_text(encoding="utf-8"))
    train, test, coverage = split_examples(examples, lexicon)
    if not test:
        raise ValueError("No held-out ambiguous targets")
    stats = ContextStatistics(space, lexicon, relations, train)
    rows = {
        name: []
        for name in (
            "uniform",
            "definition",
            "idf",
            "semantic",
            "relations",
            "examples",
            "combined",
        )
    }
    for item in test:
        scores = {name: {} for name in rows}
        for sense in lexicon.lookup(item.words[item.position]):
            key = sense.concept_id
            totals = Counter()
            for word in sorted(item.context):
                levels = [stats.evidence(key, word, d) for d in stats.levels]
                for name in levels[0]:
                    totals[name] += max(level[name] for level in levels)
                totals["combined"] += max(
                    v for level in levels for n, v in level.items() if n != "definition"
                )
            for name in rows:
                scores[name][key] = totals[name]
        for name in rows:
            rows[name].append((item.target, scores[name]))
    return {
        "coverage": coverage,
        "related_synsets": len(relations),
        "axes_per_level": [len(f) for f in stats.axis_frequency],
        "methods": {name: summarize(values) for name, values in rows.items()},
    }


if __name__ == "__main__":
    path = Path("data/generated/wordnet")
    print(json.dumps(evaluate_context(path, *load_vocabulary(path)), indent=2))
