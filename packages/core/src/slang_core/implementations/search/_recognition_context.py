"""Replay contextual requirements for identical inputs, without merging worlds."""

from slang_core.implementations.search._replay import ResultReplay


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
            self._requirements[key] = ResultReplay(
                self.context.requirements(evaluator, group), transient=(type(None),)
            )
        yield from self._requirements[key]
