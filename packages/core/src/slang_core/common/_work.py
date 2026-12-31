"""Cooperative execution of resumable work."""

from math import isfinite
from time import monotonic


class Work:
    """A resumable computation yielding at explicit, safe work boundaries."""

    def __init__(self, steps):
        self._steps = iter(steps)
        self.complete = False
        self.result = None

    def run(self, seconds=None, *, clock=monotonic):
        if seconds is not None and (not isfinite(seconds) or seconds < 0):
            raise ValueError("Evaluation time must be finite and nonnegative")
        deadline = None if seconds is None else clock() + seconds
        while not self.complete and (deadline is None or clock() < deadline):
            try:
                next(self._steps)
            except StopIteration as done:
                self.result = done.value
                self.complete = True
        return self.complete

    def close(self):
        """Release suspended execution scopes without publishing partial work."""
        close = getattr(self._steps, "close", None)
        if close:
            close()
