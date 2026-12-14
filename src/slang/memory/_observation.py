from dataclasses import dataclass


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
