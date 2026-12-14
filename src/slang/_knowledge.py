from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .language import Lexicon
from .memory import DialogueSymbols, Observation
from .semantics import CompositionProjection, Concept, SemanticSpace


@dataclass(frozen=True)
class Knowledge:
    space: SemanticSpace
    concepts: Mapping[str, Concept]
    lexicon: Lexicon
    symbols: DialogueSymbols
    unknown_response: str
    background: tuple[Observation, ...]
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
        if len({entry.id for entry in self.background}) != len(self.background):
            raise ValueError("Duplicate background observation IDs")
        for observation in self.background:
            for turn in observation.turns:
                if set((*turn.input, *turn.output)) - lexical:
                    raise ValueError(f"Unknown lexical concept in {observation.id}")
        self.composition_projection.validate(self.space)
