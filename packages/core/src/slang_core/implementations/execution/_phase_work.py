from slang_core.inference._progress import InferencePhase


class InferenceWork:
    """Charge each cooperative work unit to its declared evaluation phase."""

    def __init__(self, steps):
        self._steps = iter(steps)
        self.phase = InferencePhase.SEMANTIC
        self.complete = False
        self.result = None
        self.steps = 0

    def run(self, remaining, *, clock, deadline=None, max_steps=None):
        stop = None if max_steps is None else self.steps + max_steps
        while not self.complete and (stop is None or self.steps < stop):
            if deadline is not None and clock() >= deadline:
                return
            phase = self.phase
            if remaining[phase] is not None and remaining[phase] <= 0:
                return
            started = clock() if remaining[phase] is not None else None
            self.steps += 1
            try:
                event = next(self._steps)
                if isinstance(event, InferencePhase):
                    self.phase = event
            except StopIteration as done:
                self.complete = True
                self.result = done.value
            finally:
                if started is not None:
                    remaining[phase] = max(0, remaining[phase] - (clock() - started))

    def close(self):
        self._steps.close()
