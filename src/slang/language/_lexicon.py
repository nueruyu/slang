from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from types import MappingProxyType


@dataclass(frozen=True)
class LexicalSense:
    concept_id: str
    prior: float

    def __post_init__(self) -> None:
        if not isfinite(self.prior) or not 0.0 < self.prior <= 1.0:
            raise ValueError("Lexical priors must be in (0, 1]")


class Lexicon:
    def __init__(self, entries: Mapping[str, Sequence[LexicalSense]]) -> None:
        entries = {word: tuple(senses) for word, senses in entries.items()}
        for word, senses in entries.items():
            if not word or word.split() != [word] or not senses:
                raise ValueError(f"Invalid lexical entry: {word!r}")
            if len({sense.concept_id for sense in senses}) != len(senses):
                raise ValueError(f"Duplicate senses for {word}")
            if not isclose(sum(sense.prior for sense in senses), 1.0):
                raise ValueError(f"Lexical priors for {word} must sum to one")
        self.entries = MappingProxyType(entries)
        self.concept_ids = frozenset(
            sense.concept_id for senses in entries.values() for sense in senses
        )

    def lookup(self, word: str) -> tuple[LexicalSense, ...]:
        return self.entries.get(word, ())

    def realize(self, concept_id: str) -> str:
        candidates = [
            (sense.prior, word)
            for word, senses in self.entries.items()
            for sense in senses
            if sense.concept_id == concept_id
        ]
        if not candidates:
            raise ValueError(f"No surface form for concept {concept_id}")
        return min(candidates, key=lambda item: (-item[0], item[1]))[1]
