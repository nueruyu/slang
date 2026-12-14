from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from ._vector import SemanticVector


@dataclass(frozen=True)
class BackgroundEntry:
    id: str
    vector: SemanticVector
    span_length: int | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.vector.coordinates:
            raise ValueError("Background entries require an ID and coordinates")
        if self.span_length is not None and self.span_length < 1:
            raise ValueError("Background span length must be positive")


class BackgroundIndex:
    """Bounded candidate retrieval through sparse axis postings."""

    def __init__(self, entries: Iterable[BackgroundEntry] = ()) -> None:
        self._entries: list[BackgroundEntry] = []
        self._ids: set[str] = set()
        self._postings: dict[str, list[int]] = defaultdict(list)
        for entry in entries:
            self.add(entry)

    def add(self, entry: BackgroundEntry) -> None:
        if entry.id in self._ids:
            raise ValueError(f"Duplicate background entry: {entry.id}")
        position = len(self._entries)
        self._entries.append(entry)
        self._ids.add(entry.id)
        for axis in entry.vector.coordinates:
            self._postings[axis].append(position)

    def related(
        self, axes: Iterable[str], limit: int
    ) -> tuple[BackgroundEntry, ...]:
        if limit < 1:
            raise ValueError("Background limit must be positive")
        overlaps: Counter[int] = Counter()
        for axis in set(axes):
            # Cap the postings read even for highly frequent abstract axes.
            overlaps.update(self._postings.get(axis, [])[-limit:])
        positions = sorted(overlaps, key=lambda i: (-overlaps[i], -i))[:limit]
        return tuple(self._entries[i] for i in positions)
