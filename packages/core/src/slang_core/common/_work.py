"""Cooperative execution of resumable work."""

from math import isfinite
from time import monotonic


class Work:
    """A resumable computation yielding at explicit, safe work boundaries."""

    def __init__(self, steps):
        self._steps = iter(steps)
        self.complete = False
        self.result = None
        self.steps = 0

    def run(self, seconds=None, *, clock=monotonic, max_steps=None):
        if seconds is not None and (not isfinite(seconds) or seconds < 0):
            raise ValueError("Evaluation time must be finite and nonnegative")
        if max_steps is not None and (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, int)
            or max_steps < 0
        ):
            raise ValueError("Work steps must be a nonnegative integer")
        deadline = None if seconds is None else clock() + seconds
        stop = None if max_steps is None else self.steps + max_steps
        while (
            not self.complete
            and (deadline is None or clock() < deadline)
            and (stop is None or self.steps < stop)
        ):
            self.steps += 1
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
