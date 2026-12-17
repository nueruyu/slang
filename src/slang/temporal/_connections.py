from dataclasses import dataclass, field


@dataclass
class Connections:
    """An observed position joins all paths instantiated at that position."""

    incoming: dict[int, dict[int, list[float]]] = field(default_factory=dict)
    outgoing: dict[int, dict[int, list[float]]] = field(default_factory=dict)

    def connect(self, positions: tuple[int, ...], support: float) -> None:
        for start, end in zip(positions, positions[1:]):
            if start >= end:
                raise ValueError("A connection must advance in observation order")
            self.incoming.setdefault(end, {}).setdefault(start, []).append(support)
            self.outgoing.setdefault(start, {}).setdefault(end, []).append(support)
