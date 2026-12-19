from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType

from slang.language import Lexicon
from slang.semantic import Binding, CompositionProjection, Concept, SemanticSpace
from slang.temporal import TemporalSequence

from ._observation import DialogueSymbols


@dataclass(frozen=True)
class Knowledge:
    space: SemanticSpace
    lexicon: Lexicon
    symbols: DialogueSymbols
    unknown_response: str
    composition_projection: CompositionProjection = CompositionProjection()

    bindings: Mapping[str, Binding] = field(default_factory=dict)
    alignment_paths: tuple[TemporalSequence, ...] = ()

    @cached_property
    def implicit_bindings(self) -> Mapping[str, tuple[tuple[str, int], ...]]:
        index = defaultdict(list)
        for key in self.bindings.keys() - self.lexicon.concept_ids - self.symbols.ids:
            slots = self.bindings[key].shape.slots
            for i, slot in enumerate(slots):
                if slot not in slots[:i]:
                    index[slot.shape].append((key, i))
        return {name: tuple(entries) for name, entries in index.items()}

    @property
    def concepts(self) -> Mapping[str, Concept]:
        return self.space.concepts

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", MappingProxyType(dict(self.bindings)))
        axes = set(self.concepts)
        for key, binding in self.bindings.items():
            if key not in axes:
                raise ValueError(f"Unknown binding {key}")
            if binding.operation:
                binding.operation.validate(binding.shape, axes)
        lexical = self.lexicon.concept_ids
        if lexical - self.concepts.keys():
            raise ValueError("Lexicon references unknown concepts")
        if self.symbols.ids - self.concepts.keys() or self.symbols.ids & lexical:
            raise ValueError("Boundary symbols must be defined, nonlexical concepts")
        if self.unknown_response not in lexical:
            raise ValueError("Unknown response requires a lexical realization")
        self.composition_projection.validate(self.space)

        for path in self.alignment_paths:
            path.validate(self.space)
