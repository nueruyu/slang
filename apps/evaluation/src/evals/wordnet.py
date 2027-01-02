"""Rebuild and measure the full WordNet vocabulary, including multiword coverage."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from evals.context import evaluate_context
from slang_language import load_vocabulary
from slang_language.implementations.loading._wordnet import build_wordnet


def evaluate(root: Path) -> dict[str, object]:
    start = perf_counter()
    counts = build_wordnet(root)
    built = perf_counter()
    output = root / "generated/wordnet"
    space, lexicon = load_vocabulary(output)
    loaded = perf_counter()

    phrases = json.loads((output / "phrases.json").read_text(encoding="utf-8"))
    examples = json.loads((output / "examples.json").read_text(encoding="utf-8"))
    concepts = space.concepts
    covered = set(lexicon.concept_ids)
    for form, senses in phrases.items():
        if len(form.split()) < 2:
            raise ValueError(f"Expected a multiword form: {form!r}")
        for sense in senses:
            covered.add(sense["concept"])
    if covered != concepts.keys() or examples.keys() - concepts.keys():
        raise ValueError("Lexical coverage or example references disagree with synsets")

    links = [len(concept.parent_links.coordinates) for concept in concepts.values()]
    observed = {
        "concepts": len(concepts),
        "words": len(lexicon.entries),
        "phrases": len(phrases),
        "examples": sum(map(len, examples.values())),
        "links": sum(links),
    }
    if observed != counts:
        raise ValueError(
            f"Reloaded counts {observed} differ from build counts {counts}"
        )
    return {
        "source": json.loads((output / "source.json").read_text(encoding="utf-8")),
        "build_seconds_including_checkout": built - start,
        "load_vocabulary_seconds": loaded - built,
        "generated_bytes": sum(
            p.stat().st_size for p in output.rglob("*") if p.is_file()
        ),
        "concepts_without_parents": links.count(0),
        "concepts_with_multiple_parents": sum(n > 1 for n in links),
        "concepts_only_in_phrases": len(covered - lexicon.concept_ids),
        "context": evaluate_context(output, space, lexicon),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = json.dumps(evaluate(args.data_dir), indent=2)
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
