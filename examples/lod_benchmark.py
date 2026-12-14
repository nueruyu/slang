"""Compare exhaustive and LOD search on a synthetic coupled composition."""

import argparse
from time import perf_counter

from slang.inference import (
    CompositionRelation,
    CompositionRule,
    CompositionSlot,
    LodSearchPolicy,
    ScoringPolicy,
    infer,
)
from slang.language import LexicalSense, Lexicon
from slang.semantics import Axis, Concept, SemanticSpace, SemanticVector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=4)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--beam-width", type=int, default=1)
    args = parser.parse_args()
    if min(args.words, args.groups, args.members, args.beam_width) < 1:
        parser.error("all counts must be positive")
    if args.groups < 2:
        parser.error("at least two groups are required")

    space = SemanticSpace([
        Axis("kind", "Kind", SemanticVector({})),
        Axis("family", "Family", SemanticVector({})),
        Axis("band", "Band", SemanticVector({"family": 1.0})),
        Axis("feature", "Feature", SemanticVector({"band": 1.0})),
    ])
    concepts = {
        f"c{group}_{member}": Concept(
            f"c{group}_{member}",
            SemanticVector({
                "kind": 1.0,
                "feature": (group + (member + 1) / (args.members + 1)) / args.groups,
            }),
        )
        for group in range(args.groups)
        for member in range(args.members)
    }
    target = (args.groups - 0.5) / args.groups
    words = tuple(f"w{i}" for i in range(args.words))
    weights = tuple(
        1.0 + (args.members - member) / args.members
        for _ in range(args.groups)
        for member in range(args.members)
    )
    total = sum(weights)
    lexicon = Lexicon({
        word: tuple(
            LexicalSense(concept, weight / total)
            for concept, weight in zip(concepts, weights, strict=True)
        )
        for word in words
    })
    rule = CompositionRule(
        "benchmark",
        "combine",
        tuple(
            CompositionSlot(
                SemanticVector({"kind": 1.0, "feature": target} if i == 0 else {"kind": 1.0}),
                role=word,
            )
            for i, word in enumerate(words)
        ),
        tuple(
            CompositionRelation(left, right, ("feature",), weight=4.0)
            for left, right in zip(words, words[1:])
        ),
    )
    inference_args = (words, lexicon, concepts, space, (rule,), ScoringPolicy())
    start = perf_counter()
    reference = infer(*inference_args)
    reference_seconds = perf_counter() - start

    start = perf_counter()
    lod = infer(
        *inference_args,
        lod=LodSearchPolicy(levels=2, bins=args.groups, beam_width=args.beam_width),
    )
    lod_seconds = perf_counter() - start

    print(f"Exhaustive: {reference.evaluated_combinations:,} combinations, {reference_seconds:.4f}s")
    print(f"LOD:        {lod.evaluated_combinations:,} combinations, {lod_seconds:.4f}s")
    print(f"Coarse levels: {[level.evaluated for level in lod.lod_levels]}")
    print(f"Fine combinations: {len(lod.candidates):,}")
    print(f"Pruned: {lod.pruned}")
    print(f"Same selected result: {reference.selected == lod.selected}")
    print(f"Wall-time ratio (exhaustive / LOD): {reference_seconds / lod_seconds:.2f}x")


if __name__ == "__main__":
    main()
