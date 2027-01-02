from types import SimpleNamespace

from slang_core.implementations.search._recognition_context import (
    CachedRecognitionContext,
)


class Context:
    def __init__(self):
        self.visited = []

    def requirements(self, evaluator, group):
        for index in range(3):
            row = (group, evaluator.local["axis"], index)
            self.visited.append(row)
            yield row

    def recognition_candidates(self, extent):
        yield extent


def test_context_cache_replays_only_requested_requirements_and_isolates_worlds():
    context = Context()
    cache = CachedRecognitionContext(context)
    first = SimpleNamespace(local={"axis": "red"})
    second = SimpleNamespace(local={"axis": "blue"})
    red = cache.requirements(first, "operand")
    assert next(red) == ("operand", "red", 0)
    assert next(cache.requirements(first, "operand")) == ("operand", "red", 0)
    assert context.visited == [("operand", "red", 0)]
    assert next(cache.requirements(second, "operand")) == ("operand", "blue", 0)
    assert list(red) == [("operand", "red", 1), ("operand", "red", 2)]
    cache.clear()
    assert next(cache.requirements(first, "operand")) == ("operand", "red", 0)
    assert context.visited.count(("operand", "red", 0)) == 2


def test_replaying_context_does_not_replay_work_markers():
    class PausingContext(Context):
        def requirements(self, evaluator, group):
            yield None
            yield from super().requirements(evaluator, group)

    cache = CachedRecognitionContext(PausingContext())
    world = SimpleNamespace(local={"axis": "red"})
    first = list(cache.requirements(world, "operand"))
    second = list(cache.requirements(world, "operand"))
    assert first[0] is None
    assert second == first[1:]
