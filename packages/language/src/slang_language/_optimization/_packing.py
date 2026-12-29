"""Merge interchangeable subtrees only for idempotent reads and writes."""

from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from itertools import product

from slang_core.inference import (
    Execution,
    Interpretation,
    accepts_target,
    compile_shared,
    execute,
    interpret_all,
)
from slang_core.inference.slots import Formation
from slang_core.memory import Memory
from slang_core.relational import ResultKind
from slang_core.scoring import Comparison
from slang_core.semantic import Composition, TurnProjections

from .._knowledge import Knowledge
from ..slots import SlotChart, _TextFormation
from ._index import ShapeIndex


@dataclass(frozen=True, eq=False)
class _PackedFormation(_TextFormation):
    variants: tuple["_PackedFormation", ...] = field(
        default=(), compare=False, repr=False
    )

    def _groups(self):
        if self.variants:
            yield self
        else:
            for child in self.arguments:
                if child is not None:
                    yield from child._groups()

    def _select(self, choices):
        if self.variants:
            return choices[self]
        args = tuple(c._select(choices) if c else None for c in self.arguments)
        return replace(self, arguments=args)

    def expand(self):
        # A target can occur in both the predicate and the outer operation.
        # Pick its interpretation once for every occurrence in this tree.
        groups = tuple(dict.fromkeys(self._groups()))
        if not groups:
            yield self
            return
        for variants in product(*(g.variants for g in groups)):
            yield from self._select(dict(zip(groups, variants, strict=True))).expand()

    @cached_property
    def complete(self):
        return super().complete

    @cached_property
    def head(self):
        return super().head

    @cached_property
    def exposed(self):
        return super().exposed


class _PackedChart(SlotChart):
    formation_type = _PackedFormation

    def __init__(self, knowledge: Knowledge):
        super().__init__(knowledge, ShapeIndex)
        self.collapsed = False
        self._connection = lru_cache(maxsize=1024)(Comparison.connection)
        self._safe: set[Formation] = set()
        self._projections = TurnProjections(knowledge.space)
        self._folded: dict[Formation, Interpretation] = {}

    def add(self, word: str) -> frozenset[Formation]:
        # Only keep the frontier. Earlier spans can be recomputed if revisited.
        self._folded.clear()
        return super().add(word)

    def _protected(self, item: Formation) -> bool:
        ops = item.shape.operations
        if any(
            (
                op.predicate is not None
                or op.role is not None
                or op.result_kind is ResultKind.STATEMENT
            )
            for op in ops
        ):
            return True
        if any(slot.share_target for slot in item.shape.slots):
            return True
        exposed = item.exposed
        return any(exposed.accepts(name) for name in self._knowledge.predicate_shapes)

    def _compact(self, items: set[Formation]) -> set[Formation]:
        groups = {}
        merged = {}
        kept = set()
        for item in items:
            ops = item.shape.operations
            if not item.arguments:
                if not ops:
                    self._safe.add(item)
                kept.add(item)
                continue

            # A wrapping operation can inspect its operand as a predicate.
            # Shared targets and non-idempotent operations retain their trees.
            if self._protected(item):
                kept.add(item)
                continue
            if not accepts_target(item):
                self.collapsed = True
                continue
            if not all(child in self._safe for child in item.arguments):
                kept.add(item)
                continue
            if len(items) > 1:
                # A parent can inspect the source, head and exposed shape.
                head = item.head
                interface = (
                    item.source.concept.id,
                    item.source.key,
                    head.concept.id,
                    head.key,
                    item.exposed.id,
                )
                # Refine a grammatical group only by its observable semantics.
                # Distinct construction values may have identical projected axes.
                seen = groups.setdefault(interface, {})
                reading = compile_shared(
                    item, self._projections, self._folded, self._connection
                )
                if reading is None:
                    # A signed fork needs the full tree for every parent.
                    kept.add(item)
                    continue
                key = (
                    reading.expression,
                    frozenset(reading.operations),
                    frozenset(reading.comparisons),
                    reading.conflicts,
                    reading.expectations,
                )
                if key in seen:
                    self.collapsed = True
                    first = seen[key]
                    merged.setdefault(first, [first]).append(item)
                    continue
                seen[key] = item
                if (
                    isinstance(reading.expression, Composition)
                    and not reading.expectations
                ):
                    self._folded[item] = reading
            self._safe.add(item)
            kept.add(item)
        for representative, variants in merged.items():
            kept.remove(representative)
            kept.add(replace(representative, variants=tuple(variants)))
        return kept


def _chart(knowledge: Knowledge, words: tuple[str, ...]) -> SlotChart:
    senses = [knowledge.lexicon.lookup(w) for w in words]
    if sum(len(row) > 1 for row in senses) < 2:
        return SlotChart(knowledge, ShapeIndex)
    return _PackedChart(knowledge)


def _readings(
    knowledge: Knowledge, words: tuple[str, ...], chart: SlotChart | None = None
) -> tuple[Interpretation, ...]:
    chart = chart or SlotChart(knowledge)
    items = frozenset()
    for word in words:
        items = chart.add(word)
    return interpret_all(items, knowledge.space)


def execute_turn(
    state: Memory,
    knowledge: Knowledge,
    words: tuple[str, ...],
    *,
    question: bool,
    confidence: float = 1.0,
    observation_id: str | None = None,
) -> Execution:
    chart = _chart(knowledge, words)
    readings = _readings(knowledge, words, chart)
    if isinstance(chart, _PackedChart) and chart.collapsed:
        readings = tuple(
            replace(reading, formation=variant)
            for reading in readings
            for variant in reading.formation.expand()
        )
    result = execute(
        state,
        knowledge.apply_mood(readings, question),
        confidence=confidence,
        observation_id=observation_id,
    )
    if isinstance(chart, _PackedChart) and chart.collapsed:
        # Reconstruct diagnostics from the immutable inputs, never replay writes.
        return replace(
            result,
            _readings=lambda: knowledge.apply_mood(
                _readings(knowledge, words), question
            ),
        )
    return result
