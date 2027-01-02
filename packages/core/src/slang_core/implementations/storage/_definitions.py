"""Session definitions and immutable inheritance views, independent of addresses."""

from copy import copy
from dataclasses import replace
from functools import cached_property

from slang_core.models.semantic import Concept, SemanticSpace


class ConceptDefinitions:
    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.concepts = vocabulary
        self.introduced = set()
        self._views = {}

    @cached_property
    def space(self):
        return SemanticSpace(tuple(self.concepts.values()))

    def uses(self, concepts):
        return concepts is self.vocabulary or concepts is self.concepts

    def introduce(self, identifiers):
        additions = {
            key: Concept(key) for key in identifiers if key not in self.concepts
        }
        if additions:
            space = SemanticSpace((*self.concepts.values(), *additions.values()))
            self.introduced.update(additions)
            self.concepts = space.concepts
            self.space = space
            self._views.clear()

    def view(self, parents):
        links = tuple(
            (key, tuple(sorted(parents.get(key, ()))))
            for key in sorted(self.introduced)
        )
        if not any(values for _, values in links):
            return self.space
        if links not in self._views:
            inherited = dict(links)
            self._views[links] = SemanticSpace(
                tuple(
                    replace(concept, labels=frozenset(inherited[concept.id]))
                    if concept.id in inherited
                    else concept
                    for concept in self.space.concepts.values()
                )
            )
        return self._views[links]

    def snapshot(self):
        result = copy(self)
        result.introduced = self.introduced.copy()
        result._views = self._views.copy()
        return result
