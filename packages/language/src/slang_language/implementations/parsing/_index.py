from collections import defaultdict

from slang_language.implementations.parsing._chart import _lineage


class ShapeIndex:
    def __init__(self, items):
        self.by_shape = defaultdict(list)
        for item in items:
            for name in _lineage(item.exposed):
                self.by_shape[name].append(item)

    def candidates(self, shape):
        return self.by_shape.get(shape, ())
