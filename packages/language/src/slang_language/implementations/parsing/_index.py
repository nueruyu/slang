from collections import defaultdict


class ShapeIndex:
    def __init__(self, items, *, shapes=None):
        self.by_shape = defaultdict(set)
        for item in items:
            for shared in (False, True):
                for name in item.accepted_shapes(shapes=shapes, share_target=shared):
                    self.by_shape[name, shared].add(item)

    def candidates(self, shape, *, share_target=False):
        return self.by_shape.get((shape, share_target), frozenset())
