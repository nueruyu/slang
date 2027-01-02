"""Replay completed results while yielding work notifications only once."""


class ResultReplay:
    def __init__(self, source, *, transient):
        self.source = iter(source)
        self.transient = transient
        self.items = []
        self.complete = False

    def __iter__(self):
        index = 0
        while True:
            if index < len(self.items):
                yield self.items[index]
                index += 1
                continue
            if self.complete:
                return
            try:
                item = next(self.source)
            except StopIteration:
                self.complete = True
                return
            if isinstance(item, self.transient):
                yield item
            else:
                self.items.append(item)
