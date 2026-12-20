from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType

from slang_core.relational import Shape
from slang_core.semantic import Concept, SemanticSpace

from slang_language.language import Lexicon


@dataclass(frozen=True)
class Knowledge:
    space: SemanticSpace
    lexicon: Lexicon
    unknown_response: str

    bindings: Mapping[str, Shape] = field(default_factory=dict)

    question_marks: str = "?"
    shapes: Mapping[str, Shape] = field(default_factory=dict)
    verification_modes: Mapping[str, bool] = field(default_factory=dict)

    def verifications(self, question: bool) -> frozenset[str]:
        return frozenset(
            key for key, mode in self.verification_modes.items() if mode == question
        )

    @cached_property
    def predicate_shapes(self) -> frozenset[str]:
        return frozenset(
            binding.slots[op.predicate].shape
            for binding in self.bindings.values()
            if (op := binding.operation) and op.predicate is not None
        )

    @cached_property
    def implicit_bindings(self) -> Mapping[str, tuple[tuple[str, int], ...]]:
        index = defaultdict(list)
        for key, binding in self.bindings.items():
            if not binding.implicit:
                continue
            slots = binding.slots
            for i, slot in enumerate(slots):
                if slot not in slots[:i]:
                    index[slot.shape].append((key, i))
        return {name: tuple(entries) for name, entries in index.items()}

    @property
    def concepts(self) -> Mapping[str, Concept]:
        return self.space.concepts

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", MappingProxyType(dict(self.bindings)))
        for attr in ("shapes", "verification_modes"):
            object.__setattr__(self, attr, MappingProxyType(dict(getattr(self, attr))))
        if not isinstance(self.question_marks, str):
            raise ValueError("Expected a string of question marks")
        axes = set(self.concepts)
        for key, binding in self.bindings.items():
            if key not in axes:
                raise ValueError(f"Unknown binding {key}")
            if binding.operation:
                binding.operation.validate(binding, axes)
        lexical = self.lexicon.concept_ids
        if lexical - self.concepts.keys():
            raise ValueError("Lexicon references unknown concepts")
        if self.unknown_response not in lexical:
            raise ValueError("Unknown response requires a lexical realization")
