"""Rebuild semantic and lexical fragments from a pinned Open English WordNet release."""

import json
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Set
from graphlib import TopologicalSorter
from pathlib import Path

import yaml

__all__ = ["build_wordnet"]

_REPOSITORY = "https://github.com/globalwordnet/english-wordnet"
_RELATIONS = (
    "also",
    "attribute",
    "causes",
    "domain_region",
    "domain_topic",
    "entails",
    "exemplifies",
    "has_domain_region",
    "has_domain_topic",
    "holo_member",
    "holo_part",
    "mero_member",
    "mero_part",
    "mero_substance",
    "similar",
)
_TAG = "2026-edition"
_REVISION = "31eff7383c1e4e23e795047ee6ffa5299cc21155"


def _checkout(source: Path) -> None:
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                _TAG,
                _REPOSITORY + ".git",
                str(source),
            ],
            check=True,
        )

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=source, text=True).strip()

    if git("rev-parse", "HEAD") != _REVISION or git(
        "status", "--porcelain", "--ignored"
    ):
        raise ValueError(
            f"Expected a clean Open English WordNet {_TAG} checkout at {source}"
        )


def _read(path: Path) -> dict:
    # Preserve spellings such as "on", "no" and "001" as strings.
    with path.open(encoding="utf-8") as stream:
        return yaml.load(stream, Loader=getattr(yaml, "CBaseLoader", yaml.BaseLoader))


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            data, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        stream.write("\n")


def _lexical_entries(directory: Path, concepts: Set[str]) -> tuple[dict, dict]:
    senses: dict[str, set[str]] = defaultdict(set)
    for path in sorted(directory.glob("entries-*.yaml")):
        for lemma, entries in _read(path).items():
            for entry in entries.values():
                ids = {sense["synset"] for sense in entry["sense"]}
                if not ids or not ids <= concepts:
                    raise ValueError(f"Invalid senses for {lemma}: {sorted(ids)}")
                for form in (lemma, *entry.get("form", [])):
                    if not form.strip():
                        raise ValueError(f"Empty form for {lemma}")
                    senses[form].update(ids)
    if not senses:
        raise ValueError(f"No lexical entries in {directory}")

    words, phrases = {}, {}
    for form, ids in senses.items():
        target = words if form.split() == [form] else phrases
        target[form] = [{"concept": key, "prior": 1 / len(ids)} for key in sorted(ids)]
    return words, phrases


def _build_fragments(directory: Path, output: Path) -> dict[str, int]:
    parents: dict[str, set[str]] = {}
    descriptions = {}
    examples = {}
    relations = {}
    for path in sorted(directory.glob("*.*.yaml")):
        for key, record in _read(path).items():
            if key in parents:
                raise ValueError(f"Duplicate synset {key} in {path}")
            parents[key] = set(record.get("hypernym", [])) | set(
                record.get("instance_hypernym", [])
            )
            descriptions[key] = "\n".join(record["definition"])
            links = {r: sorted(set(record[r])) for r in _RELATIONS if record.get(r)}
            if links:
                relations[key] = links
            if record.get("example"):
                examples[key] = record["example"]
    if not parents:
        raise ValueError(f"No synsets in {directory}")
    for key, links in relations.items():
        for targets in links.values():
            for target in targets:
                if target not in parents:
                    raise ValueError(f"Unknown related concept {target} for {key}")
    for key, axes in parents.items():
        if missing := axes - parents.keys():
            raise ValueError(f"Unknown parent for {key}: {sorted(missing)}")
    TopologicalSorter(parents).prepare()

    words, phrases = _lexical_entries(directory, parents.keys())

    _write(
        output / "concepts/wordnet.json",
        {
            key: {
                "description": descriptions[key],
                "labels": sorted(axes),
            }
            for key, axes in parents.items()
        },
    )
    _write(output / "lexicon/wordnet.json", words)
    _write(output / "phrases.json", phrases)
    _write(output / "examples.json", examples)
    _write(output / "relations.json", relations)
    return {
        "concepts": len(parents),
        "words": len(words),
        "phrases": len(phrases),
        "examples": sum(map(len, examples.values())),
        "links": sum(map(len, parents.values())),
    }


def build_wordnet(root: Path) -> dict[str, int]:
    source = root / "sources/english-wordnet"
    output = root / "generated/wordnet"
    _checkout(source)
    counts = _build_fragments(source / "src/yaml", output)
    for license_file in ("LICENSE.md", "WNDB_License.txt"):
        shutil.copyfile(source / license_file, output / license_file)
    _write(
        output / "source.json",
        {
            "repository": _REPOSITORY,
            "tag": _TAG,
            "revision": _REVISION,
            "attribution": "Adapted from Princeton WordNet and Open English WordNet (CC BY 4.0)",
            "counts": counts,
        },
    )
    return counts
