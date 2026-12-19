"""Read historical alignment evidence for the observation predictor only."""

from collections.abc import Iterator

from slang.semantic import SemanticVector

from ._pattern import TemporalElement, TemporalLink, TemporalSequence, distinct_patterns


def _paths(name: str, entry: dict) -> Iterator[TemporalSequence]:
    depth = entry.get("depth", 0)
    slots = entry["slots"]
    for slot in slots:
        if slot.keys() - {"side", "requires", "importance", "weight"}:
            raise ValueError("Invalid slot evidence")
    elements = {
        i: TemporalElement(SemanticVector(s["requires"]), s.get("importance", 1))
        for i, s in enumerate(slots)
        if "requires" in s
    }
    if "anchor" in entry:
        head = TemporalElement(SemanticVector(entry["anchor"]))
        for i, element in elements.items():
            nodes = (element, head) if slots[i]["side"] == "before" else (head, element)
            yield TemporalSequence(
                f"{name}/{i}", depth, nodes, (TemporalLink(slots[i].get("weight", 1)),)
            )
    elif len(elements) == len(slots) >= 2 and all(s["side"] == "after" for s in slots):
        yield TemporalSequence(
            name,
            depth,
            tuple(elements.values()),
            tuple(TemporalLink(s.get("weight", 1)) for s in slots[1:]),
        )


def slot_paths(entries: dict) -> tuple[TemporalSequence, ...]:
    return distinct_patterns(tuple(p for k, v in entries.items() for p in _paths(k, v)))
