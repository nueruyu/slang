"""Compare evidence sources on the same withheld polysemous targets."""

import json
from collections import Counter
from dataclasses import asdict
from math import fsum
from pathlib import Path

from slang import load_vocabulary
from slang.learning import (
    ClusterIndex,
    ContextStatistics,
    Example,
    assemble,
    cluster,
    importance,
    split_examples,
)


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


def _candidate_scores(
    stats: ContextStatistics, index: ClusterIndex, candidate: Example
) -> Counter[str]:
    key = candidate.target
    totals = Counter()
    weights = [{} for _ in stats.levels]
    for word in sorted(candidate.context):
        levels = [stats.evidence(key, word, d) for d in stats.levels]
        for name in levels[0]:
            totals[name] += max(level[name] for level in levels)
        for depth, level in enumerate(levels):
            weights[depth][word] = importance(level)
        totals["combined"] += max(row[word] for row in weights)
    matches = [
        index.support(assemble(stats, candidate, d, weights[d])) for d in stats.levels
    ]
    totals["ordered"] = max(pair[0] for pair in matches)
    totals["combined_ordered"] = totals["combined"] + totals["ordered"]
    totals["combined_unordered"] = totals["combined"] + max(pair[1] for pair in matches)
    return totals


def evaluate_context(output: Path, space, lexicon) -> dict:
    examples = json.loads((output / "examples.json").read_text(encoding="utf-8"))
    relations = json.loads((output / "relations.json").read_text(encoding="utf-8"))
    train, test, coverage = split_examples(examples, lexicon)
    if not test:
        raise ValueError("No held-out ambiguous targets")
    stats = ContextStatistics(space, lexicon, relations, train)
    index = ClusterIndex()
    sizes = Counter()
    cluster_path = output.parent / "wordnet-clusters.jsonl"
    with cluster_path.open("w", encoding="utf-8") as stream:
        for item in train:
            for depth in stats.levels:
                group = cluster(stats, item, depth, training=True)
                if group.cues:
                    index.add(group)
                    sizes[len(group.cues) + 1] += 1
                    print(json.dumps(asdict(group), ensure_ascii=False), file=stream)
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
            "ordered",
            "combined_ordered",
            "combined_unordered",
        )
    }
    for item in test:
        scores = {name: {} for name in rows}
        for sense in lexicon.lookup(item.words[item.position]):
            key = sense.concept_id
            totals = _candidate_scores(
                stats, index, Example(item.words, item.position, key)
            )
            for name in rows:
                scores[name][key] = totals[name]
        for name in rows:
            rows[name].append((item.target, scores[name]))
    return {
        "coverage": coverage,
        "clusters": index.count,
        "cluster_bytes": cluster_path.stat().st_size,
        "cluster_sizes": dict(sorted(sizes.items())),
        "related_synsets": len(relations),
        "axes_per_level": [len(f) for f in stats.axis_frequency],
        "methods": {name: summarize(values) for name, values in rows.items()},
    }


if __name__ == "__main__":
    path = Path("data/generated/wordnet")
    print(json.dumps(evaluate_context(path, *load_vocabulary(path)), indent=2))
