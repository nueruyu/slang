from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .language import Lexicon
from .memory import DialogueSymbols
from .semantics import (
    CompositionProjection,
    Concept,
    SemanticSpace,
    TemporalPattern,
    TemporalSequence,
)


@dataclass(frozen=True)
class Knowledge:
    space: SemanticSpace
    concepts: Mapping[str, Concept]
    lexicon: Lexicon
    symbols: DialogueSymbols
    unknown_response: str
    temporal_patterns: tuple[TemporalPattern | TemporalSequence, ...]
    composition_projection: CompositionProjection = CompositionProjection()

    def __post_init__(self) -> None:
        object.__setattr__(self, "concepts", MappingProxyType(dict(self.concepts)))
        for key, concept in self.concepts.items():
            if not key or key != concept.id:
                raise ValueError(f"Invalid concept identity: {key}")
            self.space.validate(concept.vector)

        lexical = {
            sense.concept_id
            for senses in self.lexicon.entries.values()
            for sense in senses
        }
        if lexical - self.concepts.keys():
            raise ValueError("Lexicon references unknown concepts")
        if self.symbols.ids - self.concepts.keys() or self.symbols.ids & lexical:
            raise ValueError("Boundary symbols must be defined, nonlexical concepts")
        if self.unknown_response not in lexical:
            raise ValueError("Unknown response requires a lexical realization")
        if len({pattern.id for pattern in self.temporal_patterns}) != len(self.temporal_patterns):
            raise ValueError("Duplicate temporal pattern IDs")
        for pattern in self.temporal_patterns:
            pattern.validate(self.space)
        self.composition_projection.validate(self.space)
