from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from slang.memory import Context, DialogueSymbols, Observation
from slang.semantics import SemanticVector

from ._policy import InferencePolicy


@dataclass(frozen=True)
class _Evidence:
    id: str
    context: tuple[str, ...]
    continuation: str


class _ContinuationIndex:
    """Index observed output transitions by semantic axes at every resolution."""

    def __init__(
        self,
        observations: Sequence[Observation],
        symbols: DialogueSymbols,
        projections: Mapping[str, tuple[SemanticVector, ...]],
        policy: InferencePolicy,
    ) -> None:
        self._projections = projections
        self._policy = policy
        self._entries: list[_Evidence] = []
        self._postings: dict[tuple[int, str], list[int]] = defaultdict(list)
        for observation in observations:
            context: list[str] = []
            for i, turn in enumerate(observation.turns):
                context.extend((symbols.input, *turn.input, symbols.output))
                for j, concept in enumerate((*turn.output, symbols.end)):
                    entry = _Evidence(
                        f"{observation.id}:{i}:{j}",
                        tuple(context[-policy.context_limit:]),
                        concept,
                    )
                    index = len(self._entries)
                    self._entries.append(entry)
                    for key in self._keys(entry.context):
                        self._postings[key].append(index)
                    context.append(concept)

    def _keys(self, concepts: Sequence[str]) -> set[tuple[int, str]]:
        return {
            (depth, axis)
            for concept in concepts
            for depth, vector in enumerate(self._projections[concept])
            for axis, value in vector.coordinates.items()
            if value > 0.0
        }

    def related(self, context: Context) -> tuple[_Evidence, ...]:
        keys = self._keys(tuple(sense.concept_id for choices in context for sense in choices))
        scores: Counter[int] = Counter()
        limit = self._policy.retrieval_limit
        for key in sorted(keys):
            postings = self._postings.get(key, ())
            # Rare and detailed axes provide more specific retrieval evidence.
            weight = 1.0 / ((1 + key[0]) * max(1, len(postings)))
            for index in postings[-limit:]:
                scores[index] += weight
        indices = sorted(scores, key=lambda i: (-scores[i], i))[:limit]
        return tuple(self._entries[i] for i in indices)
