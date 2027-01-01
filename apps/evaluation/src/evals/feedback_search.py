"""Opt-in incremental semantic feedback experiment; no production defaults change."""

from dataclasses import replace
from time import monotonic

from evals._feedback_forms import MeaningOrder, leading_forms
from evals._feedback_meaning import PrefixMeanings
from evals.continuation_search import ContinuationParser, ContinuationSource
from slang_core.inference import Evaluation, RelationalChoices
from slang_core.possibility import Alternatives
from slang_language import Engine
from slang_language._text_source import text_sources


class _PrefixParser(ContinuationParser):
    def __init__(self, engine):
        super().__init__(engine, ())
        self.closures = {}
        self.previous = ()

    def add(self, word):
        self.engine.recognize((word,))
        self.words += (word,)
        self.chart.update_knowledge(self.engine.knowledge)

    def _accepts(self, node, required):
        if node.exposed.accepts(required):
            return True
        target = node.shape.result
        if node.complete or not isinstance(target, int):
            return False
        child = node.arguments[target]
        if child is not None:
            return self._accepts(child, required)
        promised = node.shape.slots[target].shape
        return bool(
            promised and self.engine.knowledge.shapes[promised].accepts(required)
        )

    def _bind(self, node, index, child):
        result = node.bind(index, child)
        if result is not None or node.arguments[index] is not None:
            return result
        slot = node.shape.slots[index]
        if child.exposed.accepts(slot.shape) or not self._accepts(child, slot.shape):
            return None
        # Only record a pending connection to the declared result shape.
        # No operand is invented, and completed formations are validated below.
        return replace(
            node,
            arguments=node.arguments[:index] + (child,) + node.arguments[index + 1 :],
        )

    def _bind_path(self, node, path, child):
        index = path[0]
        if len(path) == 1:
            return self._bind(node, index, child)
        inner = self._bind_path(node.arguments[index], path[1:], child)
        if inner is None or not self._accepts(inner, node.shape.slots[index].shape):
            return None
        return replace(
            node,
            arguments=node.arguments[:index] + (inner,) + node.arguments[index + 1 :],
        )

    def _grow(self, node, end, close=True):
        if close:
            if node not in self.closures:
                self.closures[node] = tuple(self.chart._close({node}).items - {node})
            for implicit in self.closures[node]:
                yield from self._grow(implicit, end, False)
        yield from super()._grow(node, end)

    def _read(self, start, required=None):
        yield from super()._read(start, required)
        for end in range(start + 2, len(self.words) + 1):
            senses = self.engine.introduce(self.words[start:end])
            self.chart.update_knowledge(self.engine.knowledge)
            for sense in senses:
                node = self.chart._seed(
                    sense.concept_id,
                    (start, end),
                    sense.prior,
                    sense.shape,
                    sense.novel,
                )
                node = replace(
                    node,
                    source=replace(node.source, extent=frozenset(range(start, end))),
                )
                for item in self._grow(node, end):
                    if (
                        item is None
                        or required is None
                        or self._accepts(item[0], required)
                    ):
                        yield item

    def _pack(self, node):
        if node not in self.packed:
            args = tuple(self._pack(arg) if arg else None for arg in node.arguments)
            variants = tuple(
                replace(node, source=source, arguments=args)
                for source in self.sources.get(
                    (node.source.key, node.shape), (node.source,)
                )
            )
            first = variants[0]
            self.packed[node] = (
                first
                if len(variants) == 1
                else RelationalChoices(
                    frozenset(variants),
                    first.shape,
                    first.exposed,
                    first.extent,
                    first.partitions,
                )
            )
        return self.packed[node]

    def prefixes(self):
        seen = set()
        for node in self._extensions():
            if node not in seen:
                seen.add(node)
                yield node
        for item in self._read(0):
            if item is not None:
                node, end = item
                if end == len(self.words) and node not in seen:
                    seen.add(node)
                    yield self._pack(node)

    def _extensions(self):
        position = len(self.words) - 1

        def paths(node):
            for index, _ in node.openings("after"):
                yield (index,)
            for index, child in enumerate(node.arguments):
                if child is not None and max(child.extent, default=-1) == position - 1:
                    for path in paths(child):
                        yield (index, *path)

        def pack_new(node, memo):
            if node in memo:
                return memo[node]
            args = tuple(
                pack_new(child, memo) if child else None for child in node.arguments
            )
            sources = (
                self.sources.get((node.source.key, node.shape), (node.source,))
                if node.source.key == position or node.source.key in pending_sources
                else (node.source,)
            )
            options = tuple(
                replace(node, source=source, arguments=args) for source in sources
            )
            first = options[0]
            result = (
                first
                if len(options) == 1
                else RelationalChoices(
                    frozenset(options),
                    first.shape,
                    first.exposed,
                    first.extent,
                    first.partitions,
                )
            )
            memo[node] = result
            return result

        if position == 0:
            return
        for previous in self.previous:
            pending_sources = set()
            pending = [previous]
            while pending:
                item = pending.pop()
                if not item.complete:
                    pending_sources.add(item.source.key)
                pending.extend(c for c in item.arguments if c is not None)
            for seed in self._seeds(position):
                for path in paths(previous):
                    if result := self._bind_path(previous, path, seed):
                        yield pack_new(result, {})
                for index, _ in seed.openings("before"):
                    if result := self._bind(seed, index, previous):
                        yield pack_new(result, {})


class FeedbackSession:
    def __init__(self, engine, *, confidence=1.0):
        self.engine = engine
        self.parser = _PrefixParser(engine)
        self.meanings = PrefixMeanings(engine, confidence)
        self.words = ()
        self.rows = {}
        self.formations = []
        self.history = []
        self._stream = iter(())
        self.complete = False

    def add(self, word):
        if word in self.engine.knowledge.question_marks:
            return
        if self.words:
            self.history.append(self.snapshot())
            self.parser.previous = tuple(
                sorted(set(self.formations), key=self.meanings.priority, reverse=True)
            )
        self.parser.add(word)
        self.words = self.parser.words
        self.meanings.observe(self.words)
        self.order = MeaningOrder(self.meanings)
        self._stream = leading_forms(self.parser.prefixes(), self.order)
        self.rows = {}
        self.formations = []
        self.complete = False

    def step(self):
        formation = next(self._stream, None)
        if formation is None:
            self.complete = True
            return None
        self.formations.append(formation)
        for row in self.meanings.inspect(formation):
            self.rows[row] = row
        return formation

    def run(self, *, seconds):
        deadline = monotonic() + seconds
        while not self.complete and monotonic() < deadline:
            self.step()
        return self.snapshot()

    def snapshot(self):
        return tuple(
            sorted(self.rows.values(), key=lambda row: row.log_weight, reverse=True)
        )


class FeedbackSource(ContinuationSource):
    def __init__(self, baseline, *, confidence=1.0, prefix_seconds=0.005):
        super().__init__(baseline)
        self.confidence = confidence
        self.prefix_seconds = prefix_seconds
        self.session = FeedbackSession(self.engine, confidence=confidence)
        self._formations = Alternatives(self._formed())

    def prepare_input(self):
        # Input is supplied to the session inside the resumable work stream.
        self._prepared = True
        yield

    @staticmethod
    def _ready(node):
        if not node.complete:
            return False
        rebound = replace(node, arguments=(None,) * len(node.arguments))
        for index, child in enumerate(node.arguments):
            if child is None or rebound.arguments[index] == child:
                continue
            if not FeedbackSource._ready(child):
                return False
            rebound = rebound.bind(index, child)
            if rebound is None:
                return False
        return rebound == node

    def _formed(self):
        for word in self.words:
            self.session.add(word)
            deadline = monotonic() + self.prefix_seconds
            while not self.session.complete and monotonic() < deadline:
                self.session.step()
                yield None
        seen = set()
        for formation in self.session.formations:
            if self._ready(formation) and formation not in seen:
                seen.add(formation)
                yield formation
        while not self.session.complete:
            formation = self.session.step()
            if (
                formation is not None
                and self._ready(formation)
                and formation not in seen
            ):
                seen.add(formation)
                yield formation
            else:
                yield None

    def interpretation_steps(self):
        # The shared source computes the definitive relation and semantic
        # factors. Prefix priorities are not multiplied into returned readings.
        yield from super().interpretation_steps()


class FeedbackEngine(Engine):
    def __init__(self, *args, prefix_seconds=0.005, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefix_seconds = prefix_seconds

    def evaluate(self, text, *, confidence=1.0, observation_id=None):
        sources = (
            FeedbackSource(
                source, confidence=confidence, prefix_seconds=self.prefix_seconds
            )
            for source in text_sources(self, text)
        )
        return Evaluation(
            self.memory, sources, confidence=confidence, observation_id=observation_id
        )
