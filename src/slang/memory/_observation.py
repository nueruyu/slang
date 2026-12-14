from dataclasses import dataclass


@dataclass(frozen=True)
class ObservationTurn:
    input: tuple[str, ...]
    output: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.input:
            raise ValueError("An observation requires a nonempty input")


@dataclass(frozen=True)
class Observation:
    id: str
    turns: tuple[ObservationTurn, ...]

    def __post_init__(self) -> None:
        if not self.id or not self.turns:
            raise ValueError("An observation requires an ID and turns")


@dataclass(frozen=True)
class DialogueSymbols:
    input: str
    output: str
    end: str

    def __post_init__(self) -> None:
        if len({self.input, self.output, self.end}) != 3:
            raise ValueError("Dialogue boundary symbols must be distinct")

    @property
    def ids(self) -> frozenset[str]:
        return frozenset((self.input, self.output, self.end))
