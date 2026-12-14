from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .inference import CompositionRule, ScoringPolicy
from .language import Lexicon
from .memory import EvaluationRule
from .semantics import (
    BackgroundEntry,
    CompositionProjection,
    Concept,
    SemanticSpace,
    SemanticVector,
)


@dataclass(frozen=True)
class Knowledge:
    space: SemanticSpace
    concepts: Mapping[str, Concept]
    lexicon: Lexicon
    compositions: tuple[CompositionRule, ...]
    evaluations: Mapping[str, EvaluationRule]
    scoring: ScoringPolicy
    unknown_predicate: str
    composition_projection: CompositionProjection = CompositionProjection()
    background: tuple[BackgroundEntry, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "concepts", MappingProxyType(dict(self.concepts)))
        object.__setattr__(self, "evaluations", MappingProxyType(dict(self.evaluations)))
        for key, concept in self.concepts.items():
            if not key or key != concept.id:
                raise ValueError(f"Invalid concept identity: {key}")
            self.space.validate(concept.vector)
        lexical_concepts = {
            sense.concept_id
            for senses in self.lexicon.entries.values()
            for sense in senses
        }
        if lexical_concepts - self.concepts.keys():
            raise ValueError("Lexicon references unknown concepts")
        if len({rule.id for rule in self.compositions}) != len(self.compositions):
            raise ValueError("Composition rule identifiers must be unique")
        for rule in self.compositions:
            if rule.predicate not in self.concepts:
                raise ValueError(f"Unknown predicate in {rule.id}")
            for slot in rule.slots:
                self.space.validate(slot.target)
                if (
                    slot.canonical_concept is not None
                    and slot.canonical_concept not in lexical_concepts
                ):
                    raise ValueError(f"Unknown realization concept in {rule.id}")
            for relation in rule.relations:
                self.space.validate(SemanticVector(dict.fromkeys(relation.axes, 1.0)))
        self.composition_projection.validate(self.space)
        if len({entry.id for entry in self.background}) != len(self.background):
            raise ValueError("Duplicate background entry IDs")
        for entry in self.background:
            self.space.validate(entry.vector)
        self._validate_evaluations()

    def _validate_evaluations(self) -> None:
        if not self._has_realization(self.unknown_predicate, frozenset()):
            raise ValueError("Unknown response has no realization")
        for predicate, rule in self.evaluations.items():
            if predicate != rule.predicate:
                raise ValueError("Evaluation rule identity does not match its predicate")
            compositions = [c for c in self.compositions if c.predicate == predicate]
            required = {rule.subject_role}
            if rule.operation == "assign":
                required.add(rule.value_role)
            if not compositions or any(required - c.roles for c in compositions):
                raise ValueError(f"Missing evaluation bindings for {predicate}")
            if rule.operation == "query" and not self._has_realization(
                rule.relation, frozenset({rule.subject_role, rule.value_role})
            ):
                raise ValueError(f"Missing query answer realization for {predicate}")

    def _has_realization(self, predicate: str, roles: frozenset[str]) -> bool:
        return any(
            rule.predicate == predicate and rule.roles == roles
            for rule in self.compositions
        )
