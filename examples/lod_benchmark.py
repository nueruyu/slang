"""Compare three search strategies on a synthetic coupled composition."""

import argparse
from time import perf_counter

from slang.inference import (
    CompositionRelation,
    CompositionRule,
    CompositionSlot,
    LodSearchPolicy,
    MultiscaleSearchPolicy,
    ScoringPolicy,
    infer,
    infer_multiscale,
)
from slang.language import LexicalSense, Lexicon
from slang.semantics import Axis, Concept, SemanticSpace, SemanticVector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=4)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--max-reference-combinations", type=int, default=100_000)
    args = parser.parse_args()
    if min(args.words, args.groups, args.members, args.beam_width) < 1:
        parser.error("all counts must be positive")
    if args.max_reference_combinations < 0:
        parser.error("reference cap must be nonnegative")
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
    reference_count = len(concepts) ** len(words)
    print(f"Reference assignment count: {reference_count:,}")
    lod_policy = LodSearchPolicy(
        levels=2, bins=args.groups, beam_width=args.beam_width
    )

    if reference_count <= args.max_reference_combinations:
        start = perf_counter()
        reference = infer(*inference_args)
        reference_seconds = perf_counter() - start
        start = perf_counter()
        lod = infer(*inference_args, lod=lod_policy)
        lod_seconds = perf_counter() - start
        print(f"Exhaustive: {reference.evaluated_combinations:,} assignments, {reference_seconds:.4f}s")
        print(f"LOD:        {lod.evaluated_combinations:,} combinations, {lod_seconds:.4f}s")
        print(f"Coarse levels: {[level.evaluated for level in lod.lod_levels]}")
        print(f"Fine combinations: {len(lod.candidates):,}")
    else:
        reference = None
        print("Exhaustive and original LOD skipped (reference cap)")

    start = perf_counter()
    multiscale = infer_multiscale(
        *inference_args,
        policy=MultiscaleSearchPolicy(lod_policy, background_weight=0.0),
    )
    seconds = perf_counter() - start
    print(f"Multiscale: {multiscale.evaluated_combinations:,} local pairs, {seconds:.4f}s")
    print(f"Leaf evaluations: {sum(level.leaf_evaluations for level in multiscale.multiscale_levels):,}")
    print(f"Local axes per level: {[len(level.axes) for level in multiscale.multiscale_levels]}")
    print(f"Pruned: {multiscale.pruned}")
    if reference is not None:
        expected, actual = reference.selected, multiscale.selected
        agrees = (
            expected is None and actual is None
            or expected is not None and actual is not None
            and expected.expression == actual.expression and expected.score == actual.score
        )
        print(f"Agrees with reference: {agrees}")


if __name__ == "__main__":
    main()
