import re
from collections import Counter, defaultdict
from functools import lru_cache
from math import log

from slang.language import Lexicon
from slang.semantics import SemanticSpace

from ._examples import Example


class ContextStatistics:
    """Evidence from dictionary entries and training examples only."""

    def __init__(
        self,
        space: SemanticSpace,
        lexicon: Lexicon,
        relations: dict,
        train: list[Example],
        levels: int = 3,
    ):
        if levels < 1 or not train:
            raise ValueError("Expected training examples and at least one level")
        self.space = space
        self.lexicon = lexicon
        self.relations = relations
        self.levels = range(levels)
        self.size = len(train)
        self.project = lru_cache(131072)(self.project)
        self.axes = lru_cache(32768)(self.axes)
        self.definition = lru_cache(4096)(self.definition)
        self.gloss_axes = lru_cache(4096)(self.gloss_axes)
        self.related_axes = lru_cache(4096)(self.related_axes)
        self.frequency = Counter()
        self.axis_frequency = [Counter() for _ in self.levels]
        self.support = [Counter() for _ in self.levels]
        self.cooccurrence = [defaultdict(Counter) for _ in self.levels]
        for item in train:
            self.frequency.update(set(item.words))
            for depth in self.levels:
                self.axis_frequency[depth].update(
                    {axis for word in item.words for axis in self.axes(word, depth)}
                )
                for key in self.project(item.target, depth):
                    self.support[depth][key] += 1
                    self.cooccurrence[depth][key].update(item.context)

    def project(self, key: str, depth: int) -> frozenset[str]:
        vector = self.space.project_concept(key, depth)
        return frozenset(k for k, w in vector.coordinates.items() if w > 0)

    def axes(self, word: str, depth: int) -> frozenset[str]:
        return frozenset(
            axis
            for s in self.lexicon.lookup(word)
            for axis in self.project(s.concept_id, depth)
        )

    def definition(self, key: str) -> frozenset[str]:
        return frozenset(re.findall(r"[A-Za-z]+", self.space.concepts[key].description))

    def related(self, key: str) -> frozenset[str]:
        return frozenset(
            target
            for targets in self.relations.get(key, {}).values()
            for target in targets
        )

    def idf(self, frequency: int) -> float:
        return log((self.size + 1) / (frequency + 1)) / log(self.size + 1)

    def association(
        self, key: str, word: str, depth: int, exclude_current: bool = False
    ) -> float:
        """Positive excess over background with one training observation of shrinkage."""
        removed = int(exclude_current)
        if self.size == removed:
            return 0.0
        background = (self.frequency[word] - removed) / (self.size - removed)
        return max(
            (
                self.cooccurrence[depth].get(axis, {}).get(word, 0)
                - removed
                - (self.support[depth][axis] - removed) * background
            )
            / (1 + self.support[depth][axis] - removed)
            for axis in self.project(key, depth)
        )

    def evidence(
        self, key: str, word: str, depth: int, *, exclude_current: bool = False
    ) -> dict[str, float]:
        terms = self.definition(key)
        axes = self.axes(word, depth)
        gloss = self.gloss_axes(key, depth)
        related = self.related_axes(key, depth)

        def overlap(profile: frozenset[str]) -> float:
            return max(
                (self.idf(self.axis_frequency[depth][a]) for a in axes & profile),
                default=0.0,
            ) / max(1, len(axes))

        exact = float(word in terms)
        rarity = self.idf(self.frequency[word])
        return {
            "definition": exact,
            "idf": exact * rarity,
            "semantic": overlap(gloss),
            "relations": overlap(related),
            "examples": max(0.0, self.association(key, word, depth, exclude_current))
            * rarity,
        }

    def gloss_axes(self, key: str, depth: int) -> frozenset[str]:
        return frozenset(
            axis for term in self.definition(key) for axis in self.axes(term, depth)
        )

    def related_axes(self, key: str, depth: int) -> frozenset[str]:
        return frozenset(
            axis for target in self.related(key) for axis in self.project(target, depth)
        )
