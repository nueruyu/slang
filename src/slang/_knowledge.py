from collections.abc import Mapping
from dataclasses import dataclass

from .inference import InputExpectation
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
    lexicon: Lexicon
    symbols: DialogueSymbols
    unknown_response: str
    temporal_patterns: tuple[TemporalPattern | TemporalSequence, ...]
    composition_projection: CompositionProjection = CompositionProjection()
    input_expectations: tuple[InputExpectation, ...] = ()

    @property
    def concepts(self) -> Mapping[str, Concept]:
        return self.space.concepts

    def __post_init__(self) -> None:
        lexical = self.lexicon.concept_ids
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
        for expectation in self.input_expectations:
            expectation.validate(self.space)
        self.composition_projection.validate(self.space)
