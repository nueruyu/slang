import json
from dataclasses import replace
from graphlib import TopologicalSorter
from pathlib import Path

from slang_core.implementations.data import attach_effect, concept_from_data
from slang_core.models.relational import Shape, Slot
from slang_core.models.semantic import SemanticSpace

from slang_language.models import LexicalSense, Lexicon
from slang_language.models._grammar import Knowledge


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> object:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _read_object(path: Path) -> dict[str, object]:
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _read_object_sections(directory: Path, *extra: Path) -> dict[str, object]:
    result: dict[str, object] = {}
    paths = sorted(
        path for root in (directory, *extra) for path in root.rglob("*.json")
    )
    if not paths:
        raise ValueError(f"No knowledge fragments in {directory}")
    for path in paths:
        entries = _read_object(path)
        duplicates = result.keys() & entries.keys()
        if duplicates:
            raise ValueError(f"Duplicate IDs in {path}: {sorted(duplicates)}")
        result.update(entries)
    return result


def _read_vocabulary(directory: Path) -> dict[str, object]:
    core = directory / "core" if (directory / "core").exists() else directory
    if core != directory:
        directory = directory / "language/en"
    shapes = directory / "shapes.json"
    structures = core / ("shapes.json" if core != directory else "structures.json")
    local = (directory / "concepts",) if directory != core else ()
    lexicon = directory / "lexicon.json"
    return {
        "structures": _read_object(structures) if structures.exists() else {},
        "shapes": _read_object(shapes) if shapes.exists() else {},
        "concepts": _read_object_sections(core / "concepts", *local),
        "lexicon": _read_object(lexicon)
        if lexicon.exists()
        else _read_object_sections(directory / "lexicon"),
    }


def _read_directory(directory: Path) -> dict[str, object]:
    for name in ("axes", "temporal", "alignment.json", "composition_projection.json"):
        if (directory / name).exists():
            raise ValueError(f"Unsupported knowledge section: {name}")
    surface = directory / "language/en" if (directory / "core").exists() else directory
    manifest = _read_object(
        surface / ("settings.json" if surface != directory else "knowledge.json")
    )
    if "unknown_response" not in manifest or set(manifest) - {
        "unknown_response",
        "question_marks",
        "implicit",
        "verify_statements",
    }:
        raise ValueError("Directory manifest must define unknown_response")
    return {**manifest, **_read_vocabulary(directory)}


def _slot(name, raw, entries):
    if not isinstance(raw, dict) or raw.keys() - {
        "shape",
        "optional",
        "share_target",
        "relation",
    }:
        raise ValueError("Invalid slot definition")
    if raw.get("shape") not in entries:
        raise ValueError("Unknown slot shape")
    if raw.get("relation") not in {"before", "after", "either"}:
        raise ValueError("Invalid token relation")
    return Slot(
        name=name,
        relation=raw["relation"],
        **{k: v for k, v in raw.items() if k != "relation"},
    )


def _shapes(entries: dict[str, dict]) -> dict[str, Shape]:
    if not isinstance(entries, dict):
        raise ValueError("Expected a shape dictionary")
    hierarchy = TopologicalSorter()
    for key, entry in entries.items():
        if not isinstance(entry, dict) or entry.keys() - {
            "parent",
            "slots",
            "result",
        }:
            raise ValueError(f"Invalid shape definition for {key}")
        hierarchy.add(key)
        if "parent" in entry:
            parent = entry["parent"]
            if not isinstance(parent, str) or parent not in entries:
                raise ValueError(f"Expected a single known parent shape for {key}")
            hierarchy.add(key, parent)

    shapes: dict[str, Shape] = {}
    for key in hierarchy.static_order():
        entry = entries[key]
        parent_shape = shapes[entry["parent"]] if "parent" in entry else None
        slots = entry.get("slots")
        if "slots" in entry and not isinstance(slots, dict):
            raise ValueError("Expected named slots")
        result = entry.get("result")
        if slots and result in slots:
            result = list(slots).index(result)
        if isinstance(result, str) and result not in entries:
            raise ValueError(f"Unknown result shape {result}")
        shapes[key] = Shape(
            key,
            parent_shape,
            tuple(_slot(n, slot, entries) for n, slot in slots.items())
            if slots is not None
            else None,
            result,
        )
    return shapes


def _vocabulary(data):
    shapes = _shapes(data.get("shapes", {}))
    space = SemanticSpace(
        [concept_from_data(key, entry) for key, entry in data["concepts"].items()],
    )
    structures = data.get("structures", {})
    defaults = {}
    entries = {}
    compiled = {}
    for word, senses in data["lexicon"].items():
        variants = []
        for entry in senses:
            key = entry["concept"]
            if entry.keys() - {"concept", "shape", "structure", "prior"}:
                raise ValueError("Invalid lexical entry")
            name = entry.get("shape", "default")
            if not isinstance(name, str) or (name not in shapes and name != "default"):
                raise ValueError("Expected a single known shape")
            rule = entry.get("structure")
            if (name, rule) not in compiled:
                shape = shapes.get(name, Shape("default"))
                if rule is not None:
                    if rule not in structures:
                        raise ValueError(f"Unknown structure {rule}")
                    shape = attach_effect(shape, structures[rule], set(space.concepts))
                compiled[name, rule] = shape
            shape = compiled[name, rule]
            default = defaults.setdefault(key, shape)
            prior = entry.get("prior", 1.0)
            variants.append(
                LexicalSense(key, prior, shape if shape != default else None)
            )
        entries[word] = tuple(variants)
    for key, name in data.get("implicit", {}).items():
        defaults[key] = replace(shapes[name], implicit=True)
    return space, Lexicon(entries), defaults, shapes


def load_vocabulary(path: str | Path) -> tuple[SemanticSpace, Lexicon]:
    space, lexicon, _, _ = _vocabulary(_read_vocabulary(Path(path)))
    if lexicon.concept_ids - space.concepts.keys():
        raise ValueError("Lexicon references unknown concepts")
    return space, lexicon


def load_knowledge(path: str | Path) -> Knowledge:
    path = Path(path)
    data = _read_directory(path) if path.is_dir() else _read_object(path)
    if data.keys() - {
        "concepts",
        "shapes",
        "implicit",
        "structures",
        "lexicon",
        "unknown_response",
        "question_marks",
        "verify_statements",
    }:
        raise ValueError("Unsupported knowledge fields")
    space, lexicon, bindings, shapes = _vocabulary(data)
    mode = data.get("verify_statements")
    if mode not in (None, "question", "plain"):
        raise ValueError("Unknown verification mode")
    modes = {k: mode == "question" for k in bindings} if mode else {}
    return Knowledge(
        space,
        lexicon,
        data["unknown_response"],
        bindings,
        data.get("question_marks", "?"),
        shapes,
        modes,
    )
