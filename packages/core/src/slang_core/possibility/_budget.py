"""Cooperative work limits, independent of meanings and numeric weights."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic


@dataclass(frozen=True)
class EvaluationBudget:
    relation_seconds: float | None = None
    meaning_seconds: float | None = None

    def __post_init__(self):
        for value in (self.relation_seconds, self.meaning_seconds):
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError("Evaluation time must be finite and nonnegative")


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
