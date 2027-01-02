"""Replay contextual requirements for identical inputs, without merging worlds."""

from slang_core.models.possibility import Alternatives


class CachedRecognitionContext:
    def __init__(self, context):
        self.context = context
        self._requirements = {}

    def clear(self):
        self._requirements.clear()

    def recognition_candidates(self, extent):
        yield from self.context.recognition_candidates(extent)

    def requirements(self, evaluator, group):
        key = frozenset((evaluator.local or {}).items()), group
        if key not in self._requirements:
            self._requirements[key] = Alternatives(
                self.context.requirements(evaluator, group)
            )
        yield from self._requirements[key]
