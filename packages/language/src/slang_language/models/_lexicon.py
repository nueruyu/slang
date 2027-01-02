from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from types import MappingProxyType

from slang_core.models.relational import Shape


@dataclass(frozen=True)
class LexicalSense:
    concept_id: str
    prior: float
    shape: Shape | None = None
    novel: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.prior) or not 0.0 < self.prior <= 1.0:
            raise ValueError("Lexical priors must be in (0, 1]")


class Lexicon:
    def __init__(self, entries: Mapping[str, Sequence[LexicalSense]]) -> None:
        entries = {word: tuple(senses) for word, senses in entries.items()}
        for word, senses in entries.items():
            if not word or " ".join(word.split()) != word or not senses:
                raise ValueError(f"Invalid lexical entry: {word!r}")
            if len({(sense.concept_id, sense.shape) for sense in senses}) != len(
                senses
            ):
                raise ValueError(f"Duplicate senses for {word}")
            known = tuple(s for s in senses if not s.novel)
            if any(s.prior != 1 for s in known) and not isclose(
                sum(sense.prior for sense in known), 1.0
            ):
                raise ValueError(f"Lexical priors for {word} must sum to one")
        self.entries = MappingProxyType(entries)
        preferred: dict[str, tuple[float, str]] = {}
        for word, senses in entries.items():
            for sense in senses:
                candidate = (-sense.prior, word)
                key = sense.concept_id
                if key not in preferred or candidate < preferred[key]:
                    preferred[key] = candidate
        self._forms = {key: word for key, (_, word) in preferred.items()}
        self.concept_ids = frozenset(self._forms)

    def lookup(self, word: str) -> tuple[LexicalSense, ...]:
        return self.entries.get(word, ())

    def realize(self, concept_id: str) -> str:
        try:
            return self._forms[concept_id]
        except KeyError:
            raise ValueError(f"No surface form for concept {concept_id}") from None
