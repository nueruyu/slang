"""Extend observed text using already evaluated semantic priorities."""

from collections import defaultdict
from dataclasses import replace
from time import monotonic

from slang_core.implementations.search._recognition_context import (
    CachedRecognitionContext,
)
from slang_core.implementations.search._semantic_search import SemanticSearch
from slang_core.implementations.storage.cache._references import CachedConceptComparison
from slang_core.inference import RelationEvaluator, SemanticPreview
from slang_core.models.possibility import RelationalChoices, expand_choices

from slang_language._input import TextSource
from slang_language.implementations.parsing._chart import SlotChart


class _ContinuationParser:
    """Read forward into pending operands, closing them before outer extensions."""

    def __init__(self, engine, words):
        self.engine = engine
        self.words = tuple(words)
        self.chart = SlotChart(engine.knowledge)
        self.seeds = {}
        self.sources = {}
        self.source_order = {}
        self.packed = {}
        self.binds = 0
        self.visits = 0

    def _seeds(self, position):
        if position not in self.seeds:
            self.chart.update_knowledge(self.engine.knowledge)
            nodes = tuple(
                self.chart._seed(
                    sense.concept_id,
                    position,
                    sense.prior,
                    sense.shape,
                    sense.novel,
                )
                for sense in self.engine.knowledge.lexicon.lookup(self.words[position])
            )
            groups = defaultdict(list)
            for index, node in enumerate(nodes):
                groups[node.shape].append(node.source)
                self.source_order[node.source] = index
            self.sources.update(
                {(position, shape): tuple(sources) for shape, sources in groups.items()}
            )
            # All meanings with the same declared slots use one structural
            # continuation. Their original priors and novelty remain separate.
            self.seeds[position] = tuple(
                next(node for node in nodes if node.shape == shape) for shape in groups
            )
        return self.seeds[position]

    def _read(self, start, required=None):
        if start == len(self.words):
            return
        for seed in self._seeds(start):
            for item in self._grow(seed, start + 1):
                if item is None:
                    yield None
                elif required is None or self._accepts(item[0], required):
                    yield item

    def _accepts(self, node, required):
        return node.exposed.accepts(required)

    def _bind(self, node, index, child):
        return node.bind(index, child)

    def _grow(self, node, end):
        self.visits += 1
        yield None
        # Return to a waiting parent as soon as this operand fits. Its caller
        # decides whether a still-open target can be supplied by a shared slot.
        yield node, end
        if end == len(self.words):
            return
        for index, slot in node.openings("after"):
            for child in self._read(end, slot.shape):
                if child is None:
                    yield None
                    continue
                operand, following = child
                self.binds += 1
                result = self._bind(node, index, operand)
                if result is not None:
                    yield from self._grow(result, following)
        # A following operator may accept the completed prefix on its left.
        for parent in self._seeds(end):
            for index, slot in parent.openings("before"):
                if not self._accepts(node, slot.shape):
                    continue
                self.binds += 1
                result = self._bind(parent, index, node)
                if result is not None:
                    yield from self._grow(result, end + 1)

    def _pack(self, node):
        if node not in self.packed:
            arguments = tuple(
                self._pack(arg) if arg else None for arg in node.arguments
            )
            variants = tuple(
                replace(node, source=source, arguments=arguments)
                for source in self.sources[node.source.key, node.shape]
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

    def structures(self):
        seen = set()
        for item in self._read(0):
            if item is None:
                yield None
                continue
            node, end = item
            if end == len(self.words) and node.complete and node not in seen:
                seen.add(node)
                yield self._pack(node)

    def formations(self):
        for structure in self.structures():
            if structure is None:
                yield None
            else:
                yield from expand_choices(
                    structure,
                    order=lambda variants: sorted(
                        variants, key=lambda node: self.source_order[node.source]
                    ),
                )


class _PrefixParser(_ContinuationParser):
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


class PrefixSearch:
    def __init__(self, engine, *, confidence=1.0, memory=None):
        self.engine = engine
        self.memory = engine.memory if memory is None else memory
        self.parser = _PrefixParser(engine)
        self.baseline = None
        self.context = CachedRecognitionContext(self)
        self.meanings = SemanticPreview(
            self.memory,
            context=self.context,
            comparison=CachedConceptComparison,
            confidence=confidence,
        )
        self.words = ()
        self.rows = {}
        self.log_weight = None
        self.formations = []
        self._stream = iter(())
        self.complete = False

    def recognition_candidates(self, extent):
        yield from self.baseline.recognition_candidates(extent)

    def requirements(self, evaluator, group):
        yield from self.baseline.prepare_input()
        evaluator = RelationEvaluator(
            self.memory.heap.space_for(evaluator.local or {}),
            heap=self.memory.heap,
            local=evaluator.local,
        )
        yield from self.baseline.formation_source.store.requirements(evaluator, group)

    def add(self, word):
        if word in self.engine.knowledge.question_marks:
            return
        if self.words:
            self.parser.previous = tuple(
                sorted(set(self.formations), key=self.meanings.priority, reverse=True)
            )
        self.parser.add(word)
        self.words = self.parser.words
        self.baseline = TextSource(self.engine, self.words)
        self.context.clear()
        self.meanings.refresh()
        self.order = SemanticSearch(self.meanings)
        self._stream = self.order.explore(self.parser.prefixes())
        self.rows = {}
        self.log_weight = None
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
            self.log_weight = (
                row.input_log_weight
                if self.log_weight is None
                else max(self.log_weight, row.input_log_weight)
            )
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
