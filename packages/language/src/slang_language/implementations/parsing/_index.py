from collections import defaultdict

from slang_language.implementations.parsing._chart import _lineage


class ShapeIndex:
    def __init__(self, items):
        self.by_shape = defaultdict(set)
        self.pending = set()
        for item in items:
            for name in _lineage(item.exposed):
                self.by_shape[name].add(item)
            # A shared connection can use the operation's declared shape even
            # when its result already exposes a bound target.
            for name in _lineage(item.shape):
                self.by_shape[name].add(item)
            if not item.complete:
                self.pending.add(item)

    def candidates(self, shape):
        # Pending results may acquire their required shape on completion.
        # Binding remains the authority; this index only excludes impossibilities.
        return self.by_shape.get(shape, set()) | self.pending
